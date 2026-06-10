# 1. 手动测试 LLM 服务
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-31B-it",
    "messages": [{"role": "user", "content": "Extract entities from: BERT is a method evaluated on GLUE dataset."}],
    "temperature": 0.1,
    "response_format": {"type": "json_object"}
  }'

# 2. 检查日志中是否有这些关键信息
grep "抽取成功" your_log_file.log   # 应该有
grep "JSON 解析失败" your_log_file.log  # 不应该有
grep "LLM 调用错误" your_log_file.log   # 不应该有
