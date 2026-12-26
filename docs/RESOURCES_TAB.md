# Resources tab (desktop)

Circular gauges for GPU utilization, VRAM used/total, CPU utilization and RAM used/total, plus a
Queue pane (#, Client, Model, Resource, State, Wait, ETA). Refreshes every 1.5 s while visible, on a
worker thread.

## Credit

The gauge colors come from the Interface app's "Queue usage" bar (sevinOG/interface, MIT License,
Copyright (c) 2026 sevinOG, `iface/usage.py` `bar_color`): green under 75%, amber from 75%, red from
90%. Interface has no circular gauge widget, so only the color scale is reused. The credit lives here
because `tests/test_identity.py` keeps other product names out of the `waerhouse` package.

## Data

`waerhouse/resources_view.py` uses the shapes in `docs/SCHEDULER_PROTOCOL.md` section 8. When the
broker (`wh-sched-broker`) is present, `LocalSource` reads `scheduler_broker.get_broker()`
(`resources_snapshot`, `queue_snapshot`) and fills fields the broker leaves null (for example
`gpu.util_pct`) from the desktop's own telemetry: the Windows GPU Adapter Memory counter the status
bar used, and a `typeperf` GPU Engine utilization sampler. Without the broker it reads the machine
and Waerhouse's GPU scheduler directly. Null values show as `--`.
