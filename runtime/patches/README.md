# 相邻重复约束

使用两份独立的推理源码副本，每份应用其对应的补丁。以下命令在仓库根目录执行。目标路径都应是新目录。

```bash
cp -R runtime/lladav/train "$RUN_ROOT/train-token"
cp -R runtime/lladav/train "$RUN_ROOT/train-word"
patch -d "$RUN_ROOT/train-token" -p1 < runtime/patches/token-adjacent-ban.patch
patch -d "$RUN_ROOT/train-word" -p1 < runtime/patches/word-adjacent-ban.patch
```

- Token 版屏蔽已提交左右相邻位置的相同原始 Token ID，适用于单位置提交。
- 词版将当前局部状态解码后按词检查相邻重复；原候选触发约束时，使用原始 logit 次优合法候选。分词和候选选择见 [word_constraint.py](../../experiments/word_adjacent_20261116/word_constraint.py)，放入调用程序可导入的路径。

生成时选择对应的实验 worker，核验运行时 SHA 与输出的相邻约束。句子与标点重复各有独立统计。
