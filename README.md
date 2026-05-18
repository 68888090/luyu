# luyu

Personal ML toolkit for training monitoring, diagnosis, and utilities.

## Installation

```bash
pip install git+ssh://git@github.com/yulu/luyu.git
```

For development:
```bash
git clone git@github.com:yulu/luyu.git
pip install -e ./luyu
```

Update:
```bash
pip install --upgrade git+ssh://git@github.com/yulu/luyu.git
```

## Features

### Gradient Monitor

Monitor parameter norms and gradient norms during PyTorch training with architecture-aware diagnosis.

```python
from luyu.gradient_monitor import GradientMonitor

monitor = GradientMonitor(
    model,
    module_role_map={"backbone": "image_encoder", "head": "classifier"},
    local_dir="./gradient_logs/",
)

for epoch in range(num_epochs):
    for batch in dataloader:
        loss = model(batch)
        loss.backward()
        monitor.step(epoch, iteration)
        optimizer.step()

monitor.close()
```

CLI diagnosis:
```bash
luyu-diagnose --source local --log-dir ./gradient_logs/
luyu-diagnose --source local --log-dir ./gradient_logs/ --sample-rate 10
luyu-diagnose --source local --log-dir ./gradient_logs/ --epochs 1,5,10,15,20
```
