// 受控解析样例：RepoAgent 只读取此文件，不编译或执行它。
// OrderService为包内可见类；模拟订单/库存，供解析器提取声明与行号，没有服务容器。
class OrderService {
    // 无参构造器与类同名且无返回类型；用来验证解析器能区分构造器和普通方法。
    OrderService() {}

    // 参数stock为当前库存、quantity为请求数量；校验通过返回固定字符串created。
    // 没有数据库或库存持久化，且本样例有意不使用 deductStock 的返回值。
    String createOrder(int stock, int quantity) {
        deductStock(stock, quantity);
        return "created";
    }

    // 返回stock-quantity，不修改外部库存；非法数量抛参数异常，库存不足抛状态异常。
    int deductStock(int stock, int quantity) {
        // 先检查quantity>0，再要求stock>=quantity；throw使当前方法立即异常退出。
        if (quantity <= 0) {
            throw new IllegalArgumentException("quantity must be positive");
        }
        if (stock < quantity) {
            throw new IllegalStateException("insufficient stock");
        }
        return stock - quantity;
    }
}
