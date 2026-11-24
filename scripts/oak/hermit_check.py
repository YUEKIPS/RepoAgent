"""Run the HermiT CLI against an OaK OWL export and bind the result to its draft."""

import argparse
import subprocess
from pathlib import Path

from benchmark import encoded, write_new
from prepare import digest, read_json
from schema import owl_document, require, validate

THING = "http://www.w3.org/2002/07/owl#Thing"
NOTHING = "http://www.w3.org/2002/07/owl#Nothing"


def owl_bytes(draft):
    from io import BytesIO
    output = BytesIO()
    owl_document(draft).write(output, encoding="utf-8", xml_declaration=True)
    return output.getvalue()


def inspect_owl(owl, java, jar):
    command = [str(java.resolve(strict=True)), "-Dfile.encoding=UTF-8", "-jar", str(jar.resolve(strict=True)),
               "-N", "-k", "-U", owl.resolve(strict=True).as_uri()]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    consistent = f"{THING} is satisfiable." in lines
    inconsistent = (f"{THING} is not satisfiable." in lines or
                    "org.semanticweb.owlapi.reasoner.InconsistentOntologyException" in result.stderr)
    unknown = (result.returncode != 0 and not inconsistent) or consistent == inconsistent
    classes = []
    if consistent and not unknown:
        header = next((index for index, line in enumerate(lines) if line.startswith("Classes equivalent to ")), None)
        if header is None:
            unknown = True
        else:
            rows = lines[header + 1:]
            roots = {NOTHING, "owl:Nothing", "<" + NOTHING + ">"}
            unknown = not any(row in roots for row in rows)
            classes = sorted({row.strip("<>") for row in rows if row not in roots})
    return {"state": "error" if unknown else "passed" if consistent and not classes else "rejected",
            "consistent": None if unknown else consistent, "unsatisfiable_classes": classes,
            "jar_sha256": digest(jar.read_bytes()), "owl_sha256": digest(owl.read_bytes()),
            "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def check(request_path, draft_path, output, java, jar):
    request, draft = read_json(request_path), read_json(draft_path)
    validate(draft, request)
    output.mkdir()
    owl = output / "schema.owl"
    with owl.open("xb") as file:
        file.write(owl_bytes(draft))
    result = inspect_owl(owl, java, jar)
    result["draft_sha256"] = digest(encoded(draft))
    write_new(output / "report.json", result)
    require(result["state"] == "passed", f"HermiT {result['state']}; see {output / 'report.json'}")
    return result


def require_pass(draft, output):
    report = read_json(output / "report.json")
    expected = digest(owl_bytes(draft))
    require(report["state"] == "passed" and report["consistent"] is True and not report["unsatisfiable_classes"]
            and report["draft_sha256"] == digest(encoded(draft))
            and report["owl_sha256"] == expected == digest((output / "schema.owl").read_bytes()),
            "Graph extraction requires HermiT to pass on this draft")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "draft", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--java", type=Path, required=True)
    parser.add_argument("--jar", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.request, args.draft, args.output, args.java, args.jar)
    print(f"HermiT {result['state']}: ontology consistent, no unsatisfiable classes")


if __name__ == "__main__":
    main()
