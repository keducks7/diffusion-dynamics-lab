# LLaDA-V 运行时及出处

`lladav/train` 保存本项目使用的 LLaDA-V 推理源码。该版本含论文的 dLLM-Cache、CTAR、DAR、CTEV、SlowFast 适配和观测入口。模型参数来自独立的固定 Hugging Face revision。

LLaDA-V 上游来自 [ML-GSAI/LLaDA-V](https://github.com/ML-GSAI/LLaDA-V)，基准提交见 [UPSTREAM_COMMIT](UPSTREAM_COMMIT)。缓存和相关模式参考 [dLLM-cache](https://github.com/maomaocun/dLLM-cache) 与 [Slow-Fast-Sampling](https://github.com/LiangrunFlora/Slow-Fast-Sampling)。分块与前缀缓存实验的自定义注意力入口位于 [experiments/visual_prefix_20261117](../experiments/visual_prefix_20261117)。本仓库保留原研究项目的 [Apache-2.0 许可](../LICENSE) 及源码中的版权声明。

相邻 Token 与相邻词限制使用[两套独立补丁](patches/README.md)。如需 E4 的历史原生轨迹等价性，使用基础运行时，按历史 manifest 核对 sampler 源码 SHA。
