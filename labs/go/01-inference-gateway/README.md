# Go 01 · inference-gateway：推理服务网关（连续批处理 / 限流 / 上下文窗口 / SSE）

> 对应 `docs/02-modern-llm-engineering.md` §B（推理优化：continuous batching）与 §C（上下文窗口）；解释 vLLM / SGLang 这类推理服务的「入口层」在做什么。
> 语言：Go 1.24，仅标准库。

## 包含的 4 个组件

| 文件 | 组件 | 说明 |
| --- | --- | --- |
| `scheduler.go` | **连续批处理调度器** | 最多 `maxBatch` 个请求同时 decode，一步一 token；完成后退出、等待队列补位 —— 与 vLLM continuous batching 的直觉一致 |
| `ratelimit.go` | **令牌桶限流** | 容量 `capacity`、速率 `refillRate` 每秒；并发安全（`sync.Mutex`） |
| `contextwindow.go` | **上下文窗口裁剪** | 保留 system token + 最近 token，总长 ≤ window |
| `server.go` | **HTTP 网关** | `POST /v1/completions`（OpenAI 风格 JSON）；`stream:true` 返回 SSE 流式 chunk + `data: [DONE]`；429 限流、400 非法 JSON、`max_tokens` 上限 128、prompt 窗口 64 token |

`main.go` 监听 `:8080`（可用 `ADDR` 环境变量覆盖），启动时 5 请求突发 / 1 请求每秒的令牌桶。

## 目录结构

```
01-inference-gateway/
├── go.mod
├── main.go            # 程序入口
├── scheduler.go       # 连续批处理模拟器
├── ratelimit.go       # 令牌桶
├── contextwindow.go   # TrimToWindow
├── server.go          # HTTP Handler + mock 模型
└── gateway_test.go    # 7 个测试（调度/限流/裁剪/HTTP/SSE/429/400）
```

## 测试验证的性质

- **调度**：5 个请求、maxBatch=2、每个 max_new=3；运行中批大小始终 ≤ 2，最终全部完成且各 3 个 token；等待队列在槽位释放后立即补位（1 个槽位时 a 完成 → b 进入）
- **限流**：突发 2 次后立即第 3 次被拒；1.2 秒后恢复 1 个；长时间后回满到容量上限
- **裁剪**：保留 system + 最近 token；system 单独超窗时截断 system；`window<=0` 返回 nil
- **HTTP 非流式**：`prompt:"hello llm world", max_tokens:3` → `text = "t3 t4 t5 "`、`completion_tokens=3`
- **SSE**：`content-type: text/event-stream`，2 个 chunk + `[DONE]` 共 3 行 `data: `
- **429 / 400**：令牌桶打满 → 429；非法 JSON → 400

## 如何运行

由 `.github/workflows/ci-go.yml` 在 ubuntu-latest 上执行：

```
go vet ./...
go test -v ./...
go build -o /tmp/inference-gateway .
```

（测试用 `httptest.NewServer` 起真实 HTTP 服务，不依赖外部端口）

## 与 Java 的类比

- `http.NewServeMux()` + `"POST /v1/completions"` 模式 ↔ Spring `@PostMapping`（但 Go 是标准库内置、无注解反射）
- `sync.Mutex` + `defer b.mu.Unlock()` ↔ Java `ReentrantLock` + `try/finally` / `synchronized`
- `http.Flusher.Flush()` 推送 SSE ↔ Spring `SseEmitter.send()`
- Go 的 `chan`/goroutine 能更容易地并发处理请求，但本示例的调度器故意做成同步模拟，便于单测断言

## 工业界对照

- **连续批处理**：真实实现是每次 decode step 动态增删请求、按 token 预算调度，输入侧还有 chunked prefill 与 prefix caching
- **网关职责**：限流、鉴权、计费、重试、多后端路由（router）、日志指标；生产用 Envoy / APISIX / 自研网关
- **SSE 流式**：OpenAI `stream=true`、Anthropic streaming、vLLM `chat/completions` 都是这个协议形态
