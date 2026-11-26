# 设计来源与许可

本目录是K1本地实现，运行时不导入、不链接外部复现仓库。迁移对照版本为 `SuperMimic-Reproduced` 的提交 `ba6105349069bf040f1fdad60873d13138d505a2`，版权人Yuxi Liu。状态规范化、积分、固定尺度、旋转指数/对数的稳定处理、奖励与训练调度等工程逻辑作了本地K1适配。下面保留原MIT许可及版权声明；这是许可归属说明，不是运行依赖。

与G1相关的模型、动作数据、MuJoCo代码与已训练权重未复制。参考代码冻结得到的纯数值测试向量放在本地 `tests/golden_reference.json`，测试不读取外部仓库。

```text
MIT License

Copyright (c) 2026 Yuxi Liu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
