---
layout: post
title: "score centering"
date: 2026-12-03 09:00:00+0800
description: "为什么采样器和训练器之间的一点差异会被放大？从在线与离线训练的奖励曲线出发，拆解策略梯度中的漂移项，推导 score centering。"
tags: reinforcement-learning paper-notes
categories: notes
related_posts: false
_styles: |
  #markdown-content { line-height: 1.85; }
  #markdown-content mjx-container[display="true"] { overflow-x: auto; padding: .25em 0; }
---

![Qwen3-1.7B 在 Countdown 上的评估准确率。左图为离线训练，右图为在线训练，对比 +1/0、+1/−1 和组内中心化三种奖励形式。]({{ '/assets/img/score-centering/offline-online.png' | relative_url }})
{:.img-fluid}

离线时只有非负的 +1/0 奖励是稳定的，在线时相反，通俗来说就是**为什么固定一批别人写的正确答案，模型可以学得很稳；换成模型一边生成答案、一边用这些答案训练自己，sampler 和 trainer 之间的一点差异就可能被放大？**

据此推测有两个不同的机制导致：

- 带负奖励的离线训练不稳定
- 带正奖励的在线训练不稳定

这一块的例子还是太抽象了。。。。。。。。

一些 high-level 的解释：在作者设置的 TIM 下，在线 +1/0 先提升后崩溃，而离线 +1/0 保持稳定，原因是**在线同步让采样偏差能够反复进入训练**。

## 1、首先解释一下 sampler 和 trainer

- sampler $$q_\theta$$ 表示采样器，负责生成回答
- trainer $$p_\theta$$ 表示训练器，负责读入这条回答，计算更新参数所需要的梯度

无论如何这都引起了作者的思考：*模型平均朝某个方向更新，是因为这个方向有更高的奖励，还是因为采样器本来就偏爱某些 token？*

## 2、拆解策略梯度

一条 rollout $$y$$ 对参数更新的贡献是将各个 token 的 score 分别乘以这条序列的奖励 $$R$$，再求和。约定固定前缀 $$y_{<t}$$，在奖励 $$R$$ 恒定的情况下，拆解第 $$t$$ 个 token $$y_t$$ 对参数更新所贡献的期望。其中，**score $$s_{y_t}=\nabla_\theta\log p_\theta(y_t\mid y_{<t})$$ 是某个 token 的对数概率对模型参数的梯度**，$$p_v$$ 和 $$q_v$$ 是 trainer 和 sampler 对 $$v$$ 的下一 token 概率。

### on-policy

$$
\mathbb{E}_p[R s_{y_t}]=R\mathbb{E}_p[s_{y_t}]=0
$$

因为按 $$p$$ 抽样，抽到 $$v$$ 的概率正是 $$p_v$$。在 on-policy 的情况下，$$q=p$$，也就是负责采样和负责训练求导的都是同一个模型 trainer $$p$$。把期望写成加权平均，就得到

$$
\mathbb{E}_p[s_{y_t}]
=\sum_v p_v\nabla_\theta\log p_v
=\nabla_\theta\!\left(\sum_v p_v\right)
=\nabla_\theta 1=0.
$$

### off-policy

但是由于 TIM，sampler 取样，trainer 计算，所以

$$
\bar{s}=\mathbb{E}_q[s_{y_t}]
=\sum_v q_v s_v
=\sum_v(q_v-p_v)s_v.
$$

由此可得出，原本的 $$s_v$$ 按照 $$p_v$$ 加权时恰好抵消，改成按照 $$q_v$$ 加权时则无法抵消，这也是漂移的来源。

下一个 token 的期望梯度可以写为：

$$
\mathbb{E}_q[R s_{y_t}]
=\underbrace{\mathbb{E}_q[R]\,\bar{s}}_{\text{drift}}
+\underbrace{\operatorname{Cov}_q(R,s_{y_t})}_{\text{signal}}.
$$

- 漂移项不区分哪些 rollout 成功与否，漂移项只用到了奖励的平均值
- 协方差还用到了奖励和 token 之间的配对关系

固定前缀 $$y_{<t}$$，以下所有期望都以这个前缀为条件。两个随机量分别是最终奖励 $$R$$ 和第 $$t$$ 个 token 的 score $$s_{y_t}$$。记它们在采样分布 $$q$$ 下的均值为

$$
\mu_R=\mathbb{E}_q[R],\qquad \bar{s}=\mathbb{E}_q[s_{y_t}].
$$

代入定义即可得到如下公式，注意 $$R$$ 是标量，$$s_{y_t}$$ 是向量。

$$
\operatorname{Cov}_q(R,s_{y_t})
=\mathbb{E}_q\!\left[(R-\mu_R)(s_{y_t}-\bar{s})\right].
$$

整理可得：

$$
\begin{aligned}
\operatorname{Cov}_q(R,s_{y_t})
&=\mathbb{E}_q[(R-\mu_R)s_{y_t}]-\mathbb{E}_q[R-\mu_R]\,\bar{s}\\
&=\mathbb{E}_q[(R-\mu_R)s_{y_t}].
\end{aligned}
$$

这里只是下一个 token 的协方差，我们继续对实际采到的 token 分组求平均，根据全期望公式可以得到：

$$
\mathbb{E}_q[(R-\mu_R)s_{y_t}]
=\sum_v q_v\,\mathbb{E}_q\!\left[(R-\mu_R)s_{y_t}\mid y_t=v\right].
$$

给定 $$v$$ 之后，score 就确定，可以提取到条件期望之外，但是后续的 token 仍然是随机的，所以最终奖励 $$R$$ 要在这一组的所有可能续写上取平均：

$$
\mathbb{E}_q\!\left[(R-\mu_R)s_{y_t}\mid y_t=v\right]
=\left(\mathbb{E}_q[R\mid y_t=v]-\mu_R\right)s_v.
$$

代回原式，即可得到如下公式，本质上还是优势函数的计算：

$$
\operatorname{Cov}_q(R,s_{y_t})
=\sum_v q_v\left(\mathbb{E}_q[R\mid y_t=v]-\mu_R\right)s_v.
$$

## 3、method

中心化一侧：

$$
\begin{aligned}
\operatorname{Cov}_q(R,s_{y_t})
&=\mathbb{E}_q[(R-\mu_R)(s_{y_t}-\bar{s})]\\
&=\mathbb{E}_q[(R-\mu_R)s_{y_t}]\\
&=\mathbb{E}_q[R(s_{y_t}-\bar{s})].
\end{aligned}
$$

也就是在每个固定前缀 $$y_{<t}$$ 下，只对 score 做中心化，把每个 token 原来的更新贡献替换为：

$$
R\,s_{y_t}\longrightarrow R(s_{y_t}-\bar{s}),\qquad
\bar{s}=\sum_v q_v\,\nabla_\theta\log p_v.
$$

这样就消除了偏移项。
