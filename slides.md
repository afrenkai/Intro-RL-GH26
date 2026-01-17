# What is a VLM?

- **V**ision **L**anguage **M**odel
- Input Image and/or Text Prompt
- Outputs a text
- Examples like LLaVa, Qwen-VL, and even technically bigger LLMs(even though they're multimodal)

---


# SFT is hard...

We need a lot of image, text input pairs with corresponding text answers. Also not good for specific domains or nuanced label decisions (muffin chihuahua incident)

![](https://www.startpage.com/av/proxy-image?piurl=https%3A%2F%2Fmiro.medium.com%2Fv2%2Fresize%3Afit%3A752%2F0%2AOsSLuNhChRgEWWZM.jpg&sp=1768599822Ta72e389aa0c84e19b58bdbeda3cd64de4e333b5bb4646418ac87e83feb3b23cb)
---

# Friendship ended with SFT, RL is my new best friend

- Less examples needed
- Can learn from preferences directly
- In theory, aligns with human preferences better (source: Anthropic, who I don't trust on this)


---

# Why do we need RL?

Supervised Fine-Tuning (SFT) is like teaching a student by showing them the **exact answer key**.
- "Here is the question. Here is exactly what you should write."
- **Limit:** The student can never get *better* than the teacher (the dataset).

Reinforcement Learning (RL) is like **practice problems**.
- "Try to solve this." -> "Wrong."
- "Try again." -> "Correct! Good job."
- **Advantage:** The student learns *strategies* to solve new problems, potentially surpassing the teacher.


---

# Policy? Agent? What?

Think of a **Policy** as a "Strategy Guide".
- It tells the **Agent** (the AI) what action to take in any situation.
- In LLMs, the "action" is just "picking the next word".
- A "good policy" picks words that form correct, helpful answers.
- A "bad policy" picks random gibberish.

**Reinforcement Learning** is just the process of updating this Strategy Guide based on results (Rewards).

---

# RL 101: The Setup

Imagine training a dog (the **Agent**).

1. **Environment**: The living room.
2. **State ($s$)**: "Sit!" command is heard.
3. **Policy ($\pi$)**: The dog's brain deciding what to do.
   - 10% chance to bark.
   - 40% chance to jump.
   - 50% chance to sit.
4. **Action ($a$)**: The dog sits.
5. **Reward ($r$)**: You give a treat (+1).

Over time, the **Policy** updates: "When I hear 'Sit', I should sit to get the treat."

---

# RL 101: The Vocabulary

Before we optimize, let's define terms:

- **Agent**: Our VLM (Gemma).
- **State ($s$)**: The input image + prompt.
- **Action ($a$)**: Generating the next token.
- **Policy ($\pi_\theta$)**: The model's strategy (probability distribution over tokens).
- **Reward ($r$)**: The score we give the final text (0 or 1).

**The Goal**: Find parameters $\theta$ that maximize expected cumulative reward.

---

# GRPO: The Math

**G**roup **R**elative **P** olicy **O**ptimization.

Instead of a Critic, we generate a **group** of $G$ outputs $\{o_1, o_2, ..., o_G\}$ for the same input $q$.

The objective tries to maximize:
$$J(\theta) = \mathbb{E}[ \frac{1}{G} \sum_{i=1}^G A_i \cdot \frac{\pi_\theta(o_i|q)}{\pi_{old}(o_i|q)} ]$$

- **$A_i$ (Advantage)**: Standardized reward. How good is output $o_i$ compared to the group average?
  $$A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r)}$$
- **Ratio**: $\frac{\pi_\theta}{\pi_{old}}$ checks how much the policy changed. We clip this to prevent instability (KL divergence penalty).

---

# PPO 

- Classic RL algorithm (Proximal Policy Optimization)
- Uses a **Critic** (Value Model) to estimate expected reward.
- $L_{\text{CLIP}(\theta)} = \hat{\mathbb{E}}_{t}[\min(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t)]$

**Problem:**
- Keeping a second model (Critic) in memory is expensive!
- Especially for VLMs (already huge).

---

# GRPO vs PPO

- **PPO**: Needs Actor + Critic.
- **GRPO**: Removes the Critic. Uses the average reward of a *group* of outputs as the baseline.
- **Result**: Saves memory, works just as well (DeepSeekMath).


---

# KL Divergence

- **K**ullback-**L**eibler Divergence
- Measures how different two probability distributions are.
- We want our new policy $\pi_\theta$ to improve, but not stray *too far* from the reference model (Gemma base).
- **Why?** To prevent "reward hacking" (model outputting garbage that happens to satisfy the simple reward function).
- GRPO adds a KL penalty term to the objective: $-\beta D_{KL}(\pi_\theta || \pi_{ref})$

---

# Why DeepSeek?

DeepSeek-R1 popularized GRPO.

- **DeepSeekMath**: Showed GRPO matches PPO performance without the critic.
- **R1-Zero**: Trained on pure RL (no SFT first!) using only binary rewards (correct/incorrect).
- **Aha Moment**: The model *learned to reason* (Chain-of-Thought) automatically to get higher rewards.
- **We are replicating this**: Using simple rewards to encourage reasoning tags `<REASONING>`.

---

# Reward Functions

How do we teach the model?

1. **Formatting Reward**: 
   - Must enclose thoughts in `<REASONING>...</REASONING>`
   - Must enclose answer in `<SOLUTION>...</SOLUTION>`
   
2. **Correctness Reward**:
   - Parsed content of `<SOLUTION>` must match the ground truth.

---

# The Recipe (Our Stack)

1. **Model**: Gemma 3 4B (Vision-capable).
2. **Library**: Unsloth (Fast LoRA) + TRL (HuggingFace RL).
3. **Dataset**: MathVista (Visual Math problems).

---
