---
layout: post
title: "Rethinking Groups：论文阅读笔记"
date: 2026-11-03 09:00:00+0800
description: "关于分组、负样本惩罚与 supporting tokens 的阅读笔记，记录实验观察、NTF 方法和证据上的疑问。"
tags: reinforcement-learning rlvr paper-notes
categories: notes
related_posts: false
_styles: |
  #markdown-content { line-height: 1.85; }
  #markdown-content h2 { margin-top: 2rem; }
  #markdown-content img { max-width: 100%; height: auto; }
  #markdown-content table { min-width: 640px; }
  #markdown-content th, #markdown-content td { padding: .7rem; vertical-align: top; }
---

***善源于整体原因，恶源于任何缺陷***

***The role of the “group” and show that its underlying function is not merely to estimate baselines but to prevent false penalties on negative samples.***

**直觉：一条回答失败时，保留它大部分熟练的生成模式，把负向更新集中在少量低概率位置。**

## 两个观察结果

- 单rollout强化学习的训练不稳定性源于负样本
- 为每个prompt同时提供正负样本即可恢复稳定训练

## 引入实验

![单次采样、多次采样与组内 baseline 的训练奖励曲线]({{ '/assets/img/rethink-group/figure-1.png' | relative_url }})
{:.img-fluid .rounded .z-depth-1}

![Group Norm 与 Batch Norm 的示意图]({{ '/assets/img/rethink-group/figure-2.png' | relative_url }})
{:.img-fluid .rounded .z-depth-1}

- RF++[1] → RF++[2]：皆为批次级别的优势计算方式，但是增加了同题的采样次数
- RF++[2] → RF++ w/ Baseline[2]：增加减去同题均值

## 进一步详细归因

![不同负向信号强度下的奖励、熵、梯度范数与回答长度]({{ '/assets/img/rethink-group/figure-3.png' | relative_url }})
{:.img-fluid .rounded .z-depth-1}

- **训练的不稳定性主要由负样本驱动，而非正样本**
    - 奖励下降的同时，熵突然大幅上升
    - 梯度范数突然升高，是训练可能不稳定的警报；它单独不能证明模型已经崩溃。
    - 模型做对的题突然变少了；与此同时，它对下一步生成什么更不确定，训练产生了更大的梯度，回答也变得更长。

<div class="table-responsive" markdown="1">

| 指标 | 直观含义 | 在本文中的作用 |
| --- | --- | --- |
| 奖励 Reward | 回答或任务完成得好不好 | 看训练表现是否提高 |
| 熵 Entropy | 模型对下一步生成什么有多不确定 | 看输出分布是否变得分散 |
| 梯度范数 Gradient norm | 当前梯度向量有多大 | 看训练信号是否突然变强 |
| 序列长度 Sequence length | 一条回答生成了多少 token | 看生成过程是否变长、是否难以结束 |

</div>

## 提出假设

- 缺乏正样本的情况下，负样本会导致一些 supporting tokens被惩罚
- 当正样本和负样本被联合优化的时候，正样本可通过其共享的supporting tokens来抵消负样本的错误惩罚

![高概率和低概率 n-gram 在正确回答中的命中率]({{ '/assets/img/rethink-group/figure-4.png' | relative_url }})
{:.img-fluid .rounded .z-depth-1}

- 图解：
    - gram表示连续的token数
    - hit表示，***错误回答***的n-gram在***正确回答***中被找到的概率
    - High-probability tokens 表示在生成的所有token中，按照原先的生成概率进行排序，截取前90%作为 high-probability
    - **`这部分做得很粗糙很粗糙。`**
        - **比较范围：** 在任意一条正确回答中出现就算命中，还是逐对比较正负回答后取平均？
        - **重复计数：** 同一个片段在错误回答中出现五次，算五个候选，还是去重后算一个？
        - **最终汇总：** 把所有题目的命中数和候选数合起来算，还是先算每道题的命中率，再对题目取平均？
        - 同一个文字在不同上下文里可以产生不同梯度；回答长度、权重和优化器也会改变抵消程度

<div class="table-responsive" markdown="1">

| 提出了什么问题 | 设计了什么实验 | 得到什么答案，边界在哪里 |
| --- | --- | --- |
| 多采样本身是否足以稳定训练？ | 比较 RF++ 每题 1 条、每题 2 条，以及每题 2 条再加组内 baseline | 在该设置下，两条采样延缓了崩溃，加入组内 baseline 的版本更稳定；但它同时改变了样本权重和有效训练样本 |
| 不稳定是否与负向更新有关？ | 固定正向信号，改变负 advantage 的系数，观察奖励、熵、梯度范数和长度 | 负向信号越强越容易提前崩溃；减弱后更稳定。支持负向更新参与致因，尚未定位具体是哪类 token |
| 高概率部分是否更常被正确回答共享？ | 对 MATH500 每题采样 10 次，比较失败回答中高低概率 n-gram 在正确回答里的出现率 | 高概率 n-gram 重叠更多。支持共享性，不能直接证明因果责任 |
| 分组是否改变了更新对权重主导方向的扰动？ | 在静态样本上分析不同 token 子集及正负联合梯度的 SVD 投影 | 观察到作者预期的投影差异；缺少沿训练过程的动态因果验证 |
| NTF 能否让单次采样数学训练可行？ | 在 Qwen2.5-Math 1.5B、7B 上比较 RF++、C-RF 加过滤前后的表现 | 正文报告过滤缓解崩溃；数学结果具有竞争力，但 7B 上仍弱于 GRPO |
| 能否推广到多步智能体？ | 在 ALFWorld 和 WebShop 上测试 C-RF+NTF | 成功率优于表中基线；WebShop 的连续 task score 并非全面领先，RF+++NTF 也未成功训练 |
| 过滤比例是否重要？ | 改变屏蔽比例，观察 1000 步训练 | 屏蔽 80% 或 90% 较稳定；完全取消负样本时出现另一种退化 |

</div>

## 方法

**1、正确回答照常训练，错误回答进行token筛选**

- 概率最高的约 90%：屏蔽其直接负向训练项。
- 概率最低的约 10%：保留其负向训练项。

**2、分母仍然使用完整回答长度。**

![使用完整回答长度作为分母的公式笔记]({{ '/assets/img/rethink-group/figure-5.png' | relative_url }})
{:.img-fluid .rounded .z-depth-1}

![筛选 token 后的负向更新公式笔记]({{ '/assets/img/rethink-group/figure-6.png' | relative_url }})
{:.img-fluid .rounded .z-depth-1}

## weakness

> **在失败轨迹中，低条件概率能够可靠地区分应该被纠正的部分与应该保留的部分。**
> 

这个假设依赖于预训练先验大体适合当前任务。

但模型可能很自信地使用一个错误规则，也可能对正确的新 API、罕见数字、外语名称或有效探索缺乏信心。条件概率表达的是模型的熟悉程度和预测倾向，与行为的正确性没有必然对应关系。

例如，模型很熟练地把新接口写成旧接口格式。错误参数可能概率很高，NTF 把它保护起来；罕见但正确的对象标识符概率很低，反而承担负向更新。

除了这个根本假设，还有三个证据上的薄弱处。

**一个是选 token 与减弱负梯度没有充分分离。**

正文 Figure 3 已经表明，单纯减弱负向系数也能明显稳定训练。NTF 又使用完整长度作分母。论文没有充分比较：

- 最低概率 10%；
- 随机 10%；
- 所有 token，但负向系数乘 0.1；
- 进一步匹配负梯度范数的版本。

因此，现有实验没有完全回答：**到底是选对位置有效，还是减弱负向信号有效，或者两者共同有效。**

**另一个是共享文字、共享梯度和能力保护之间还有缺口。**

相同 token 的上下文可能不同，梯度未必相近。相似梯度也只有在权重、长度归一化和更新时机合适时才会充分抵消。SVD 的静态投影不足以单独证明能力受损来自这些方向。

甚至论文引用的 cancellation 工作，强调的是低置信度、相同 token 之间较强的耦合；本文强调高概率 token 的共享与主导子空间关联。这些观察涉及不同统计量，可以并存，但不能直接当成完全一致的机制证据。[Cancellation Hypothesis](https://arxiv.org/html/2605.08666v1)