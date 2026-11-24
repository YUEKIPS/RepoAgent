"""Validate a draft against its build request and export an OWL schema for reasoning."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from prepare import read_json


OWL = "http://www.w3.org/2002/07/owl#"
XSD = "http://www.w3.org/2001/XMLSchema#"
NAMESPACE = "urn:repoagent:oak:config:"
IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9]*\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(value, fields, label, *, nonempty=True):
    require(isinstance(value, list) and (value or not nonempty), f"Invalid {label} list")
    for record in value:
        require(isinstance(record, dict) and set(record) == fields, f"Invalid {label} fields")
    return value


def names(rows, label):
    result = {}
    for row in rows:
        name = row["name"]
        require(isinstance(name, str) and IDENTIFIER.fullmatch(name), f"Invalid {label} name")
        require(name not in result, f"Duplicate {label} name: {name}")
        result[name] = row
    return result


def validate(draft, request):
    require(isinstance(draft, dict) and set(draft) == {
        "requirements", "entities", "relations", "design_evidence", "gaps",
    }, "Invalid draft fields")
    for key in ("requirements", "gaps"):
        require(isinstance(draft[key], list) and
                all(isinstance(x, str) and x.strip() for x in draft[key]), f"Invalid {key}")
    require(draft["requirements"], "Task requirements are required")
    entities = names(records(draft["entities"], {"name", "identity", "properties"}, "entity"), "entity")
    relations = names(records(draft["relations"], {"name", "source", "target", "conditional"},
                              "relation"), "relation")
    require(not entities.keys() & relations.keys(), "Entity and relation names overlap")
    for name, entity in entities.items():
        props = names(records(entity["properties"], {"name", "type"}, "property"), "property")
        for prop in props.values():
            require(prop["type"] in ("string", "integer", "boolean"), f"Unknown property type: {name}")
        identity = entity["identity"]
        require(isinstance(identity, str) and props.get(identity, {}).get("type") == "string",
                f"Invalid identity property: {name}")
    for name, relation in relations.items():
        require(all(isinstance(relation[k], str) and relation[k] in entities
                    for k in ("source", "target")), f"Unknown relation endpoint: {name}")
        require(type(relation["conditional"]) is bool, f"Invalid condition flag: {name}")

    contents = json.loads(request["messages"][1]["content"])
    spans = {}
    for case in [*contents["examples"], *contents.get("prior_evidence", [])]:
        spans.setdefault(case["question_id"], []).extend(case["excerpts"])
    required = entities.keys() | relations.keys()
    supported = set()
    for entry in records(draft["design_evidence"],
                         {"element", "question_id", "path", "start_line", "end_line"}, "evidence"):
        element = entry["element"]
        require(isinstance(element, str) and element in required, "Evidence has unknown element")
        start, end = entry["start_line"], entry["end_line"]
        require(type(start) is int and type(end) is int and isinstance(entry["question_id"], str)
                and any(w["path"] == entry["path"] and w["start_line"] <= start <= end <= w["end_line"]
                        for w in spans.get(entry["question_id"], ())),
                f"Evidence outside the modelling input: {element}")
        supported.add(element)
    require(supported == required, "Missing source spans for: " + ", ".join(sorted(required - supported)))


def owl_document(draft):
    root = ET.Element("Ontology", xmlns=OWL, ontologyIRI=NAMESPACE.rstrip(":"))

    def iri(kind, name):
        return ET.Element(kind, IRI=NAMESPACE + name)

    def axiom(kind, *terms):
        ET.SubElement(root, kind).extend(terms)

    for entity in draft["entities"]:
        name = entity["name"]
        axiom("Declaration", iri("Class", name))
        for prop in entity["properties"]:
            full_name = f"{name}/{prop['name']}"
            axiom("Declaration", iri("DataProperty", full_name))
            axiom("DataPropertyDomain", iri("DataProperty", full_name), iri("Class", name))
            axiom("DataPropertyRange", iri("DataProperty", full_name),
                  ET.Element("Datatype", IRI=XSD + prop["type"]))
        axiom("HasKey", iri("Class", name), iri("DataProperty", f"{name}/{entity['identity']}"))
    for rel in draft["relations"]:
        name = "relation/" + rel["name"]
        axiom("Declaration", iri("ObjectProperty", name))
        axiom("ObjectPropertyDomain", iri("ObjectProperty", name), iri("Class", rel["source"]))
        axiom("ObjectPropertyRange", iri("ObjectProperty", name), iri("Class", rel["target"]))
        # Runtime applicability lives in graph facts and function evaluation.
        axiom("AnnotationAssertion",
              ET.Element("AnnotationProperty", IRI="http://www.w3.org/2000/01/rdf-schema#comment"),
              ET.Element("IRI"), ET.Element("Literal", datatypeIRI=XSD + "boolean"))
        root[-1][1].text = NAMESPACE + name
        root[-1][2].text = str(rel["conditional"]).lower()
    ET.indent(root)
    return ET.ElementTree(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("owl", type=Path)
    args = parser.parse_args()
    draft = read_json(args.draft)
    validate(draft, read_json(args.request))
    with args.owl.open("xb") as output:
        owl_document(draft).write(output, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    main()
