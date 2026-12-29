# FKD 标注审计报告

- 总条目：20751
- 跨 split 源：0
- 重复 image_path 组：0
- label vs is_real 不一致：0
- FF++ 测试源交集：0

## 每数据集

| dataset | n | real | fake | sources |
|---|---|---|---|---|
| ffpp | 16751 | 8376 | 8375 | 699 |
| sowaiba | 4000 | 2000 | 2000 | 2000 |

## 源级泄漏检查

**PASS**：无跨 split source_id。
**PASS**：与 FF++ 测试源交集为 0。
**PASS**：与外部测试集（如有 manifest）交集为 0。
