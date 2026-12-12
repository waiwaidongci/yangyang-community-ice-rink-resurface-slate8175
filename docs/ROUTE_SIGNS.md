# 换路牌与带队单

`service/domain/route_signs.py` 在既有 JSON/CLI/SQLite 服务中增加一套独立但同库的
路牌调度能力。所有动作仍通过统一入口调用：

```http
POST /v1/actions/<action>
Content-Type: application/json
```

CLI 同样可用：

```sh
python3 -m service --db state/route.sqlite3 configure-route-sign-case --input case.json
python3 -m service --db state/route.sqlite3 query-route-trips --json '{"case_id":"shanwan"}'
```

## 标准流程

1. `configure-route-sign-case`：提交有向道路图、四趟（或任意批次）试走、开门时刻、
   每趟时限、队伍/容量约束，以及“正在用”和“收工时”两套路牌。
2. `query-route-trips`：领队指定的去处已在建案时确定为 `destination`。返回每趟是否
   可赶、按现场路牌走出的路线、秒数、到达时刻、容量峰值，以及 `feasible_count`。
   未挂牌（当前路牌为空）或显式 `follow_signs=false` 时，枚举不重复经过冰场的简单
   有向路径，只要存在一条满足开门、时限、整冰+缓冲和容量的路线就算该趟可行。
3. `sign-route-ticket`：为可行趟次签发带队单。单号可由调用方通过 `ticket_id`
   指定；未指定时服务生成。签单时按**此刻路牌**重算路线，并把当时路线、边和秒数
   不可变快照存入 `route_tickets`。
4. `report-route-passage`：凭带队单号上报经过的牌/冰场。上报乙场会自动把该单路线中
   乙及其前面的甲标记为已通过；乱序、晚到或重复上报均接受。
5. `plan-route-sign-changes`：以当前路牌和所有带队单的上报位置为准，搜索每次只转
   一块牌、可临时指向别处、且每个中间配置都让全部报来趟次可行的序列。返回帕累托
   前沿、两个单项最优值和服务选定的换牌单。
6. `confirm-route-sign-turn`：场务每转一块后来确认。服务在同一写事务内再次检查
   邻接关系、带队单锁、全部趟次安全和目标步骤；核准后才更新路牌并记录转牌流水。
7. `read-route-ticket`：按单号回读原始快照。转牌、补报或新签都不会改变原单的
   `vertices`、`edges` 和 `travel_seconds`。
8. `read-route-sign-order`：按换牌单号回读选定序列、帕累托前沿和两个单项最优值。

`query-route-trips`、`read-route-ticket`、`read-route-sign-order`、
`inspect-route-sign-state` 和 `list-route-tickets` 注册为只读动作，走 WAL 只读连接，
不开启写事务、不追加审计行；处理函数也带 `readonly_action` 标记，因此即使调用方未传
`READONLY_ACTIONS`，直接使用 `Application` 也会走该快路径。

## 杉湾示例的关键结果

图（秒）：

- 甲→乙 120，乙→丁 60；
- 甲→丙 30，丙→丁 60；
- 甲→丁 180；
- 甲→戊 60，戊→乙 30，乙→丙 60。

四趟出发偏移为 `0/30/60/90`，丁在 `180` 开门，每趟步行时限 `240`。开工牌为
`甲→乙、乙→丁、丙→丁、戊→乙`，路线 `甲-乙-丁` 为 180 秒，四趟到达时刻为
`180/210/240/270`，因此 `feasible_count=4`。

收工牌为 `甲→戊、乙→丙、丙→丁、戊→乙`，目标路线
`甲-戊-乙-丙-丁` 为 `60+30+60+60=210` 秒。

帕累托搜索得到两个代表性方案：

| 方案 | 转牌次数 | 期间最长路线秒数 | 步骤 |
| --- | ---: | ---: | --- |
| 最少转牌（默认签发） | 2 | 240 | `乙: 丁→丙`，随后 `甲: 乙→戊` |
| 教练最优时长 | 3 | 210 | `甲: 乙→丁` 临时直行，`乙: 丁→丙`，再 `甲: 丁→戊` |

因此：

- `best_turns=2`；
- `best_longest_seconds=210`；
- 默认单 `turns=2, longest_seconds=240`；
- 相对各自最好成绩 `extra_turns=0`、`extra_seconds=30`。

默认策略按 `(转牌次数, 最长秒数)` 字典序选择；调用 `plan-route-sign-changes` 时传
`prefer="seconds"` 可选择 `(最长秒数, 转牌次数)` 的方案。响应中的
`pareto_plans`、`minimum_turn_plan` 和 `minimum_duration_plan` 保留全部非支配方案；
任何被另一方案在次数或时长上单边改善的序列都不会作为选定单发出。

## 动态锁

若某带队单的已签路线还包含未上报通过的牌，该牌就被所有此类单号锁定。例如只有一队
签了 `甲-乙-丁` 且尚未报乙时，确认转乙会返回 `409 route_sign_locked`。该队上报
乙后，系统按路线前缀认定甲、乙均已通过，乙牌解锁；多队时必须最后一队也报过乙。
不需要等到队伍到达丁。

## 输入兼容

图可接受：

```json
{"甲": {"乙": 120}, "乙": {"丁": 60}, "丁": {}}
```

或边列表、`rinks` 目录行。路牌可接受 rink→target 映射或
`[{"rink":"乙","to":"丙"}]`。常用别名字段包括 `time_limit`、`max_travel_seconds`、
`capacity`、`reserved_people`、`group_size`、`buffer`、`current_signs/initial_signs`
和 `target_signs/closing_signs`。英文 `A/B/C/D/E` 与中文 `甲/乙/丙/丁/戊` 在同一
示例中可互换识别。

完整可重放步骤见 `fixtures/route_signs_canonical.json`，回归测试见
`tests/test_route_signs.py` 与 `tests/test_route_sign_http.py`。
