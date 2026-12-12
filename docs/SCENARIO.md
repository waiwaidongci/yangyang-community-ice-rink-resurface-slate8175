# 相邻冰场的冰面翻修队列和预约截止时间的操作演示

在工程根目录对新库运行 `python3 -m service --db state/demo.sqlite3 demo`。输出逐步列出结构化响应。使用 `python3 -m service actions` 获取其余操作，`rank-rink-resurface-slates` 是一个可单独调用的业务入口。按下表准备前置状态后，再执行该动作。

| 步骤 | 动作 | 核对字段或状态 |
| --- | --- | --- |
| 1 | `stage-rink-calendar-caps` | `accepted` |
| 2 | `publish-rink-connections` | `version` |
| 3 | `measure-ice-surface-reservations` | `revision`、`incident_count` |
| 4 | `rank-rink-resurface-slates` | `status`、`revision` |
| 5 | `measure-ice-surface-reservations` | `revision`、`opened` |
| 6 | `diagnose-incidents` | `incident_count` |
| 7 | `release-rink-resurface-plan` | HTTP 409 |
| 8 | `rank-rink-resurface-slates` | `status`、`options` |
| 9 | `measure-ice-surface-reservations` | `revision`、`closed` |
| 10 | `compare-invariant-residuals` | `changed_rule_count` |
| 11 | `rank-rink-resurface-slates` | `status`、`revision` |
| 12 | `release-rink-resurface-plan` | `status`、`revision` |
| 13 | `inspect-release` | `current_validity` |
| 14 | `diagnose-incidents` | `incident_count` |
