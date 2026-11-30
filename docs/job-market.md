# What LLM-training job postings ask for, and how minigpt maps to them

This page summarises a hand scan of public LLM-training job postings from late November 2026 (every
page was read on 30 November 2026): frontier labs, big tech, startups, and Chinese labs. It gives
the skill counts, the degree and experience bars, the roles the scan judged reachable without a
PhD, and a table that maps each skill to what minigpt already shows, what the planned tracks add and
what stays missing. The counts are rough hand tallies of a sample, not a census, and several
companies could not be read. Use the page to choose what to practise, not to predict hiring.

**Reading time:** about 15 minutes. **You can skip this if** you already chose your next projects
and do not want to check them against the market.

## 1. How the scan was done

Five research reports. Four are groups of postings; the fifth is a cross-check.

| Group | Companies read | Postings read in full | Counts |
|---|---|---|---|
| Frontier labs | Anthropic, OpenAI | 46: 24 Anthropic, 22 OpenAI. The Anthropic Fellows Programme (A18, a 4-month programme, not a job) is among the 24 | by hand, ±1 |
| Big tech | xAI, Google / DeepMind, Microsoft, Meta, Apple, Amazon, NVIDIA | 42 in full plus 1 partial (Apple A7), 43 rows in the register: xAI 9, Google 10, Microsoft 5, Meta 4, Apple 7 (6 full), Amazon 4, NVIDIA 4. The report's text says "43 in full plus 1 partial", which the register does not support; its tallies and degree split use all 43 | by hand; a skill counts once per posting, required or preferred |
| Startups and other labs | 28 boards: Mistral, Cohere, Together, Fireworks, Thinking Machines, Baseten, Modal, Perplexity, Liquid AI, Cursor, Cognition, Hugging Face, Scale, Aleph Alpha, Poolside, Sakana, LG, Upstage, Preferred Networks, plus single postings at ByteDance Seed, Alibaba Qwen and Tencent Hunyuan | Register: 15 full reads (14 marked "full", plus Scale's single read) and 43 postings seen only as requirement sections, 58 in all. The report's summary says "about 55" with "about 9 read in full". The ByteDance, Qwen and Tencent postings here may also be in the Chinese-labs group; they were not de-duplicated | lower bounds, from snippets of up to about 800 characters |
| Chinese labs | DeepSeek, Moonshot, MiniMax, Zhipu, StepFun, ByteDance Seed, Alibaba Qwen, Tencent Hunyuan, Baidu, iFlytek, JD, Kuaishou, Xiaomi, Meituan | 34 in full, plus 3 recursive-self-improvement (RSI) roles | by hand, ±2 is noise |
| Cross-check | Anthropic, OpenAI, DeepMind, Cohere, Mistral, Hugging Face, Meta | 30 in full | by keyword judgement |

The cross-check overlaps the other groups. By my comparison of posting IDs, 16 of its 30 postings
are also in the frontier or big-tech registers (6 Anthropic, 7 OpenAI, 1 DeepMind, 2 Meta). It is
shown as a second opinion, never added to a total.

How to read the counts:

- Each posting is coded once per skill, required or preferred. A counted skill is not always a hard
  requirement.
- Counts measure what postings say, not what interviews test (Anthropic notes some of its interviews
  are done in Python).
- Postings were picked by title keyword, so this is a sample, not a census. The big-tech report did
  not run a full-text search to confirm its zeros.

### Companies that could not be read, or only partly

- **Anthropic and OpenAI.** Boards list 634 and 877 postings. About 75 and 65 titles matched the
  filter; 46 were read. The Anthropic board page rendered only 53 research roles, and the rest came
  from a JSON feed with no department field. Three RL roles linked from one posting were not in the
  board list, so they may be closed.
- **Google, Microsoft, Meta.** Google: two pages said "Job not found" (Gemini Large Scale
  Pretraining, Staff Agentic Post Training), and pages show no dates. Microsoft: four searches found
  no Microsoft AI (MAI) or Phi posting; the report says this does not prove none exist. Meta: the
  search page is JavaScript-only, so the board could not be listed; two pages were dead; no dates.
- **Apple, NVIDIA, Amazon.** Apple pages were read through the `r.jina.ai` proxy of Apple's own
  URLs. NVIDIA Workday pages did not render. Amazon queries for "Nova" and "AGI Foundations" returned
  nothing.
- **DeepSeek.** No detail page on `talent.deepseek.com` or Moka loaded. 8 of 32 roles were read
  through third-party mirrors, whose wording may lag the official text.
- **Not read at all.** SenseTime, Shanghai AI Lab, BAAI, Huawei, Baichuan, 01.AI (Chinese-labs
  report); Databricks, Writer, SSI, AI21, Unsloth, Naver, Kakao, Samsung, Rakuten (startups report).
- **Possibly stale.** Moonshot, Xiaomi and Zhipu items (Zhipu's looks 2025-era) and 2024-2025
  Cohere and Baseten postings may not be live.

### Where the reports disagree

- Big tech: "43 in full plus 1 partial" in the report's text; the register has 42 full plus 1 partial
  (43 rows). Startups: "about 9" full reads in the text, 15 in the register. This page uses the register
  counts and says what each count covers.
- DeepSeek listing: the startups report saw 34 roles, with about 10 LLM-related and titles only. The
  Chinese-labs report saw 32 and could not reproduce 34. 13 of the 32 are in AI-core categories.
- The startups report lists Moonshot, Zhipu and StepFun as unread and Baidu as not searched. The
  Chinese-labs report read 5, 1, 2 and 1 postings for them, mostly through third-party copies. The
  China column below uses the Chinese-labs report.
- For the same skill the cross-check and the group tallies can differ because the samples differ
  (profiling: 15 of 30 vs 7 of 46 at frontier labs; interpretability: 2 of 30 vs 6 of 46).

## 2. The skills table

Each cell is a count of postings that name the skill. "–" means the report did not tally it. A and O
split the frontier count into Anthropic (of 24) and OpenAI (of 22).

| Skill | Frontier (46 read) | Big tech (43 rows: 42 full, 1 partial) | Startups, others (about 55 seen; 15 full) | China (34 read) | Cross-check (30) |
|---|---|---|---|---|---|
| RL and post-training | 18 (A12, O6); RLHF named 6 | 24; reward model or preference 11 | ≈12 | 21 | 12 |
| Evals, benchmarks, graders | 20 (A10, O10) | 17 | ≈10 | 11 | 16 |
| Distributed training | 14 (A10, O4) | 13 | ≈15 | 13 | 15 |
| PyTorch or JAX named | PyTorch 11, JAX 6 | 22 (JAX 17, TPU 3) | ≥22 | – | PyTorch 14, JAX 10 |
| Profiling, performance | 7 (A3, O4) | 12 | – | 7 (kernels and profiling together) | 15 |
| GPU kernels (CUDA, Triton) | 6 (A2, O4) | 9 | ≈6 | see above | – |
| Inference engines (vLLM, SGLang) | 1 (O1) | 11 | ≈6 | 5 | 4 (with quantization and KV cache) |
| Data: dedup, filters, mixtures, synthetic | dedup or filters 2; synthetic 6 | 11 | ≈8 (curation, pipelines) | 14 | 10 |
| Publications | 0 required | 17 | ≈10, "preferred, never required" | ≈20, usually preferred | 9 (with open source) |
| Quantization, low precision | quantization 1; numerics 4 | 8 | – | – | 4 (with inference) |
| Distillation | 0 | 5 | – | 4 (on-policy distillation) | 2 |
| Kubernetes, Slurm, Ray | Kubernetes 6; no Slurm, no Ray | Spark or Ray 4 | ≈8 | Ray 0 | 5 |
| RL environments, sandboxing | environments 8; sandboxing 5 | agent or tool use 17 | – | – | – |
| Safety, red-teaming | 6 (A3, O3) | 6 | – | – | 4 |
| Fault tolerance, reproducibility | 6 (A3, O3) | 2; experiment-tracking tool 0 | – | – | 4; no tool named |
| Statistics, experiment rigour | 3 (A2, O1) | – | – | – | in the evals row, 4 postings |
| Named stacks: verl, slime, Megatron, DeepSpeed | 0 | 1 (NVIDIA N2 names VeRL, Slime, SkyRL, OpenRLHF, Megatron-Core) | Modal names slime, verl, TRL | verl 3, Megatron 7, DeepSpeed 4 | – |
| Competition awards (ACM, NOI, IOI) | – | – | – | ≈12 | – |

The frontier report also counts Python 22 (A16, O6), interpretability 6, scaling laws 3 and
architecture or attention variants 4. "–" in the competition row means the Western reports did not
look for it.

### One exact quote per skill

Western quotes are from the reports. Each links to the posting as read on 30 November 2026; a link
may be dead now. Apple, Anthropic and xAI each number their postings, so the company is spelled out.

| Skill | Quote | Posting |
|---|---|---|
| RL | "Experience with reinforcement learning, particularly in long-horizon or sparse-reward settings" | [Anthropic A1](https://job-boards.greenhouse.io/anthropic/jobs/5489567008) |
| Evals | "Have designed, run, and analyzed evaluations for ML models at scale" | [Anthropic A4](https://job-boards.greenhouse.io/anthropic/jobs/5198255008) |
| Distributed training | "Hands-on experience training large models in a distributed setting, including the tradeoffs between data, tensor, and pipeline parallelism" | [Anthropic A3](https://job-boards.greenhouse.io/anthropic/jobs/5438044008) |
| PyTorch or JAX | "Strong proficiency with PyTorch or JAX and experience running training workloads on GPUs/TPUs." | [Apple A2](https://jobs.apple.com/en-us/details/200634821-4170) |
| Profiling | "Hands-on performance engineering experience: profiling, roofline analysis, latency/throughput optimization, and root-cause investigation in complex production systems" | [Anthropic A10](https://job-boards.greenhouse.io/anthropic/jobs/5224564008) |
| GPU kernels | "Develop and tune low-level CUDA kernels (GeMM, Attention, etc.), using CUTLASS, Tensor Cores, and Nsight for maximum performance" | [xAI X7](https://job-boards.greenhouse.io/xai/jobs/5052040007) |
| Inference engines | "Familiarity with vLLM, SGLang, or equivalent LLM inference libraries." | [Microsoft M4](https://apply.careers.microsoft.com/careers/job/1970393556998542) |
| Data | "Familiarity with data filtering, deduplication, data mixture optimization, and learned data quality signals." | [Apple A5](https://jobs.apple.com/en-us/details/200690818) |
| Publications | "Published research in leading peer-reviewed conferences (e.g., NeurIPS, ICML, ICLR, ACL, EMNLP) and/or demonstrated significant industry influence in the field of AI" | [Meta Me1](https://www.metacareers.com/profile/job_details/1419173033108804) |
| Quantization | "Strong knowledge in quantization and numerics in LLM inference and training" | [xAI X5](https://job-boards.greenhouse.io/xai/jobs/5180223007) |
| Distillation | "Experience in reinforcement learning, on-policy distillation" | [Apple A6](https://jobs.apple.com/en-us/details/200694347-0836) |
| Kubernetes | "Experience with Kubernetes" | [Anthropic A7](https://job-boards.greenhouse.io/anthropic/jobs/4613568008) |
| Sandboxing | "Experience with virtualization and sandboxed code execution environments" | [Anthropic A15](https://job-boards.greenhouse.io/anthropic/jobs/5254364008) |
| Safety | "Expertise in designing and scaling automated evaluation frameworks, red-teaming pipelines, or dynamic benchmarks to identify behavioral edge cases and security vulnerabilities." | [Google G1](https://www.google.com/about/careers/applications/jobs/results/116238829865575110-research-engineer-gemini-agent-safety-post-training-deepmind) |
| Fault tolerance | "Build fault tolerance into every layer: failure detection, isolation, and recovery that keep long-running jobs making progress without human intervention" | [Anthropic A8](https://job-boards.greenhouse.io/anthropic/jobs/5438030008) |
| Statistics | "Ability to design rigorous experiments at scale, including baselines, ablations, and enough statistical care to trust a result that costs real compute" | [Anthropic A3](https://job-boards.greenhouse.io/anthropic/jobs/5438044008) |
| Named stacks | "familiar with the serving (e.g., vLLM, SGLang) and training (e.g., slime, verl, TRL) toolchains and can go deep on at least one" | Modal, FDE - ML ([board feed](https://api.ashbyhq.com/posting-api/job-board/modal); the report records no posting ID) |

Chinese quotes. P = the lab's own page, T = third-party copy. Where a company had several postings
and the report does not say which one holds the quote, the link is the company's listing.

| Skill | Quote (translation) | Source |
|---|---|---|
| RL | "熟悉 RLHF / RLVR / PPO / GRPO 等主流强化学习框架与范式" (familiar with mainstream RL frameworks such as RLHF/RLVR/PPO/GRPO) | DeepSeek, T: [Ivyea listing](https://jobs.ivyea.com/companies/deepseek) (8 mirrors read) |
| Data | "负责 MinHash 去重、向量去重等关键环节" (own MinHash dedup and vector dedup) | DeepSeek, T: same listing |
| Evals | "不满足于'刷benchmark'" (not content with benchmark-chasing) | DeepSeek, T: same listing |
| Kernels | "使用 CUDA、Ascend C 和 TileLang，设计、实现并长期维护 GEMM、Attention" (design and maintain GEMM and Attention with CUDA, Ascend C, TileLang) | DeepSeek, T: same listing |
| Distributed | "掌握至少一种大模型训练框架或并行方案，如 Megatron-LM、DeepSpeed 等" (know at least one training framework or parallelism scheme) | StepFun, T: [framework](https://jobs.ivyea.com/jobs/2033) or [pretraining](https://jobs.ivyea.com/jobs/2234) |
| Megatron | "对 Verl、Megatron 等分布式训练方法有深入理解" (deep understanding of Verl, Megatron) | Xiaomi, T: [opennash](https://jobs.opennash.com/companies/xiaomi/jobs/0b63157887b4bef184f5/) |
| DeepSpeed | "PyTorch+DeepSpeed、Megatron-LM" | Kuaishou, T: [opennash](https://jobs.opennash.com/companies/kuaishou-technology/jobs/4c6111f968d3a4f41479/) |
| Inference engines | "熟悉LLM推理引擎（如vLLM，SGLang）的实现" (familiar with how inference engines like vLLM/SGLang are implemented) | Qwen, P: [VL](https://careers-tongyi.alibaba.com/off-campus/position-detail?positionId=7000033602) or [post-training](https://careers-tongyi.alibaba.com/campus/position-detail?positionId=199900280055) |
| On-policy distillation | "RLHF、RLVR、RLAIF、OPD" | iFlytek, T: [offerseek](https://offerseek.ai/jobs/19305) |
| verl, slime | "业界知名RL框架团队（如verl、roll、slime等）" (well-known RL framework teams such as verl, roll, slime) | Moonshot, T: [RL](https://betteropc.com/learnai/jobs/moka-moonshot-2046b627-c20c-4e83-b6fe-c4269ce40eab) is one of 5 read; the report does not pin the quote |
| Competition awards | "具有ACM等编程竞赛获奖者优先" (ACM-type winners preferred) | Moonshot, T: same caveat |
| Papers | "First-author publications in accredited ML/AI conferences" | ByteDance PhD intern, P: [joinbytedance](https://joinbytedance.com/search/7670325736893565189) |

## 3. What differs by region

- **Tools and methods are named in Chinese postings.** They name verl, slime, Megatron, SGLang,
  TileLang, on-policy distillation (OPD), DAPO and MinHash. The frontier scan found no posting that
  names Slurm, Ray, Triton, DeepSpeed, FSDP or Megatron. Western exceptions: NVIDIA N2, Modal's
  FDE role, and inference-stack names at xAI and NVIDIA (vLLM, SGLang).
- **Degrees are stated outright.** Chinese postings usually write 本科, 硕士 or 博士. Western
  postings mostly write "or equivalent experience". Details in section 4.
- **Signals the Western scan did not report.** Competition medals ("NOI/CMO/CPhO 银牌及以上",
  silver or above); school rank ("顶尖高校院系排名前 5%", top 5% at a top university) and filters
  (Moonshot RL: "985/211高校研究生以上学历或优秀本科生", a 985/211 graduate or a strong
  undergraduate; iFlytek: "重点院校", key universities); a first-author paper with "引用过 100"
  (over 100 citations) that need not be formally published; 2027-graduate campus (校招) cohorts;
  "擅长与 Code Agent 合作" (good at working with code agents).
- **Model structure appears in text.** MiniMax lists "Attention、MoE、条件计算、参数共享、量化及缓存机制"
  (attention, MoE, conditional compute, parameter sharing, quantization, caching).
- **DeepSeek lowers the experience bar on two roles.** Framework role: "我们欢迎没有大模型经验，但计算机基础素质扎实、对 AGI 有热情的同学加入"
  (welcome people without LLM experience who have strong CS fundamentals and passion for AGI).
  Kernels role: "不在意你是否有相关背景" (we do not mind if you lack the background). The same kernels
  role requires "良好的中文沟通能力" (good Chinese communication).
- **Years of experience** are named in only three Chinese postings: Qwen "2 年", Zhipu "0-5 年",
  ByteDance "2+ years".
- **Within the Western scan** the startups report sees three styles. Frontier-style labs (Cohere,
  Mistral, Thinking Machines, Sakana, Aleph Alpha) want depth in one stage; papers are a "bonus".
  Platforms (Together, Fireworks, Baseten, Modal) want 2-5+ years and customer-facing work. Applied
  companies (Upstage, Preferred Networks, Cursor) want product engineering and a strong language
  requirement (Japanese N1 at Preferred Networks, Korean in Upstage's posting).

## 4. Degrees and experience

| Group | Degree and experience as counted in the report |
|---|---|
| Frontier (46) | 1 of 46 states an advanced degree as a qualification (Anthropic A14: "Advanced degree (MS or PhD) in Computer Science, Machine Learning, or a related field"). Anthropic A11 lists one under "good fit". A PhD appears with "or research experience" or "or equivalent" in 3 OpenAI roles (O5, O12, O18). 0 make publications mandatory. Anthropic's default is a "Bachelor's degree or an equivalent combination of education, training, and/or experience". Stated years: 5-10+ (A5), 5+ (A11), 4+ (A9), 2+ (OpenAI O5); 8+ preferred in A17 and A23; Staff-level roles: A11, A17, A20, A23 |
| Big tech (43) | 16 of the 43 register rows want an MS or PhD, usually with "or equivalent experience". 27 want a bachelor's degree or state none. All 9 xAI postings state no degree, apart from X9's bachelor's. xAI's senior model roles (X2, X5) require "1B+ parameters". NVIDIA seniority is 6-12+ years, mostly managers |
| Startups, others (about 55 seen) | PhD required: 1 (Modal Research Post-Training). PhD or Master's: Scale. Master's: Sakana ("Master's degree or equivalent experience"), LG, Tencent ("硕士及以上学历"). Bachelor's or equivalent: Thinking Machines (most), Fireworks, Baseten. Cursor's senior version needs "3+ years of hands-on experience training or post-training large neural networks (1B+ parameters)" |
| China (34) | About 11 state 硕士 or higher (Zhipu, Moonshot RL Infra, iFlytek, Kuaishou, the Qwen VL role among them). About 7 state 本科 or higher. DeepSeek's research roles state no degree |

### Roles the startups report calls realistic without a PhD

The label is the report's reading of each posting's stated requirements, not evidence of who got
hired. "Gap" is the report's comparison with the repo's state when it was written.

| Role | Supporting line (exact) | Gap versus minigpt |
|---|---|---|
| [Mistral, Research Engineer, Tokenizer & Protocols](https://api.ashbyhq.com/posting-api/job-board/mistral.ai) | "Excellent understanding of tokenizers: BPE and other tokenization algorithms, special tokens, chat templates, and tokenizer training; ideally hands-on experience with libraries such as tiktoken or Hugging Face tokenizers." | Match for byte-level BPE. Must be near Paris or London |
| Mistral, Evaluation Engineer, Applied AI | "2+ years of industry experience (e.g., in software, AI, or consulting), or a PhD." | Eval statistics, customer-facing work |
| Thinking Machines, Software Engineer, Evaluation Platform / Infra | "Two years of post-grad work experience as a software engineer or ML engineer, exclusive of internships." | Eval depth beyond a standard error |
| Aleph Alpha, AI Researcher, Pre-training | "…shown through research (e.g., a PhD, a strong MS'c thesis, or publications), open-source contributions, or substantial professional or substantial personal projects." | Multi-GPU training |
| Hugging Face, Open-Source ML Engineer | "A public track record of open-source contributions, for example merged pull requests to ML or data libraries, that we can review on GitHub" | Upstream merged PRs |
| Cursor, Model Engineer, RL Data | Only qualification listed: "Experience writing production-quality code in Python, PyTorch, JAX, Rust, or C++" | The senior version needs 1B+ parameters |
| Sakana, MTS (LLM Development) | "Master's degree or equivalent experience"; "Experience designing, running, and debugging multi-GPU machine learning jobs in a shared compute environment" | DDP or FSDP; business-level Japanese |
| Modal, FDE - ML | "2+ years of professional ML engineering experience"; "familiar with the serving (e.g., vLLM, SGLang) and training (e.g., slime, verl, TRL) toolchains and can go deep on at least one" | Serving and RL frameworks |

Other signals in the reads: all xAI roles state no degree. Microsoft M2 (a PhD role) accepts
"…or through impactful open-source contributions." in place of publications. Gaps by frequency in
the startups postings: multi-GPU or FSDP, vLLM or SGLang, CUDA or Triton, Kubernetes, Slurm or Ray,
and eval rigour.

### Roles outside China at Chinese labs

P = the lab's own page; T = third-party copy or aggregator. From the Chinese-labs report.

| Company | What was seen | Link | Source |
|---|---|---|---|
| ByteDance Seed | English roles in San Jose. Infra role pays USD 254,400 to 480,000. The PhD intern role requires US work authorisation and offers no sponsorship. Seed says it has labs "在中国、新加坡、美国" | [infra](https://joinbytedance.com/search/7699908150601992453), [LLM](https://joinbytedance.com/search/7233349076828490043), [intern](https://joinbytedance.com/search/7670325736893565189) | P |
| Tencent | Hunyuan Omni-Modal researcher, Palo Alto, USD 140,400 to 264,000, English text | [Workday](https://tencent.wd1.myworkdayjobs.com/en-US/Tencent_Careers/job/Hunyuan-Multimodal-Algorithm-Researcher--Omni-Modal---_R106623) | P |
| MiniMax | "Research Lead, Large Language Models", San Francisco, English text | [Feishu](https://vrfi1sk8a0.jobs.feishu.cn/index/position/7687134817943472447/detail) | P |
| Moonshot | Agentic RL role, bilingual, "Locations: Beijing · Shanghai · Shenzhen · Singapore · Silicon Valley"; posted April 2026 | [listing](https://attentionhead.ai/jobs/mk-moonshot-ai-d4a6a175-6506-4746-a6f4-2b736c0ce339) | T copy of the Moka board |
| Zhipu | Kuala Lumpur listed as a location; no role read | [joinus](https://www.zhipuai.cn/en/joinus) | P |
| DeepSeek | Only Beijing, Hangzhou and Ulanqab | [talent.deepseek.com](https://talent.deepseek.com/) | P |
| Alibaba Qwen | Reported to be hiring in Seattle and Sunnyvale; single auto-generated source, not counted; no official posting read | [report](https://eyas.cc/en/events/a4003afe-2f91-4b8b-836a-05d7c5683508) | T |

[Rest of World](https://restofworld.org/2026/chinese-ai-labs-hire-silicon-valley-engineers-openai-anthropic/)
(T, 9 November 2026) says MiniMax had about 16 San Francisco openings and Seed had 71 US positions,
and that DeepSeek advertises only in China.

## 5. Self-improvement roles

The last planned item (an automated experiment loop) has counterparts in hiring. The OpenAI and
Sakana postings were read in full on the lab's own page (P); the DeepSeek line is from a T mirror.

- **OpenAI, RSI team** ([posting](https://jobs.ashbyhq.com/openai/7243bdb7-7f75-4dff-a10f-18bd7296f632)):
  "build AI systems that accelerate and ultimately conduct high-quality research at OpenAI"; duties
  include "Design evaluations for research judgment, hypothesis generation and testing, and
  long-horizon experiment execution." No degree stated.
- **OpenAI, Researcher, RSI Safety** ([posting](https://jobs.ashbyhq.com/openai/5a9e68f6-30b5-40c0-aa8c-c822c59140d0)):
  scalable oversight, automated auditing, monitorability, "Track progress toward automation of
  technical staff".
- **Sakana AI, RSI Lab** ([posting](https://sakana.ai/careers/member-of-technical-staff-rsi-lab/)):
  "redesigning the AI development process itself with AI." Tokyo, English, visa help offered.
- **DeepSeek Frontier** ([Ivyea 2372](https://jobs.ivyea.com/jobs/2372), T): the research group's
  scope is "持续学习、模型自进化、下一代模型架构、下一代学习算法" (continual learning, model
  self-evolution, next-generation architectures and learning algorithms). The bonus list includes
  "self-evolve、auto research、AI for AI" (the posting's own English terms).

## 6. Skill to minigpt: what exists, what is planned, what stays missing

"Shows today" is taken from the README, `docs/labs.md` and the recipes. "Tracks add" is the planned
work list: Track 1 foundation, Track 2 architecture comparison at about 20M parameters, Track 3
job-specific, and the last item, the automated experiment loop. No result exists for any of it.

| Skill | minigpt shows today | Tracks add | Still missing after the tracks |
|---|---|---|---|
| RL and post-training | `grpo`, `ppo`, `reward-model`, `dpo`, `reason-rft`; 20 published recipes tested ([README](../README.md#other-labs-published-recipes), [`rl-losses.md`](recipes/rl-losses.md)) | Track 1: check of the importance ratio in `grpo` (`--mu 1` makes it exactly 1 at lag 0 and temperature 1). Track 3: DAPO clip-higher, stale rollouts with importance-sampling masking, cross-stage OPD, one run on verl or slime | RL on a model above 1B parameters; real tasks beyond addition and a calculator; async RL at scale |
| RL environments, sandboxing, reward hacking | Calculator tool-use RL ([`tool-rl.md`](recipes/tool-rl.md)); `hack-demo` and the CoT monitor ([README](../README.md#cot-monitor-and-reward-hacking)) | Track 3: sandboxed coding RL environment | Environments at production scale; hardening a verifier against real exploits |
| Evals and statistics | Wilson and bootstrap CIs, paired bootstrap with Holm correction (`eval --paired-vs`, [README](../README.md#evaluation-pipeline), [protocol](protocol-dpo-paired-bootstrap.md)); `benchmark` with standard errors ([`chat-model.md`](recipes/chat-model.md#3-benchmarks)) | Track 1: paired differences, clustered standard errors, minimum detectable effect, pass^k. Track 2: one leaderboard, 3 paired seeds, bits per byte | Grader validation against humans; eval infrastructure at scale; live-run monitoring |
| Distributed training | None: the repo trains on one device | Track 1: DDP with a 2-process parity test | Scaling efficiency; FSDP, tensor, pipeline and expert parallelism; multi-node; NCCL tuning |
| Profiling, MFU | `--bf16`; an SDPA flag; throughput measured for four model sizes ([`chat-model.md`](recipes/chat-model.md#model-and-how-its-size-was-chosen)) | Track 1: profiler, bf16, `torch.compile`, tokens/s, MFU, peak memory | Triton or CUDA kernels (no track includes kernel work) |
| Inference engines | A per-layer KV cache in `generate` ([README](../README.md#problem)) | Track 3: batched inference; speculative decoding with MTP drafts | Continuous batching, routing and tail latency on a fleet; vLLM or SGLang experience |
| Data | A word 8-gram overlap check on Alpaca rows ([`contamination.py`](judge-eval/contamination.py)); byte-level BPE; replay for continued pretraining | Track 1: dedup, quality filter, benchmark-contamination check | Web-scale pipelines (the postings name Spark, Ray, Rust) |
| Quantization, low precision | None ([`labs.md`](labs.md) lists FP4 QAT as missing) | Track 3: post-training vs quantization-aware training. Track 2: BitNet b1.58. Track 1: bf16 | Real FP8 or FP4 kernels and formats such as MXFP4; accuracy above 1B parameters |
| Architecture knowledge | Toy DeepSeek-V4 flags: MoE, MTP, mHC, CSA, Muon ([README](../README.md#toy-deepseek-v4-architecture)); block ablation ([`chat-model.md`](recipes/chat-model.md#1-block-ablation-pre-registered-rule)) | Track 2 (a)-(h) at about 20M parameters and equal tokens | Confirmation at larger scale or long context |
| Distillation | Single and multi-teacher OPD ([README](../README.md#on-policy-distillation-opd), [`consolidation.md`](recipes/consolidation.md)) | Track 3: cross-stage on-policy distillation | Distillation from a strong teacher at scale |
| Safety, red-teaming, interpretability | `guard` with probe and cascade ([`constitutional-classifiers.md`](recipes/constitutional-classifiers.md)); CoT monitor | None in the named tracks | Red-teaming real models; dictionary-learning probes |
| Fault tolerance, reproducibility | Seeded runs; deterministic BPE tie-break ([README](../README.md#design-decisions)) | Track 1: resume, determinism, run manifest | Cluster fault tolerance, on-call work |
| Named stacks | None | Track 3: one run on verl or slime | Megatron, SGLang, vLLM at scale |
| Models above 1B parameters | Largest model trained here: 50.6M ([`chat-model.md`](recipes/chat-model.md#2-the-chat-model)) | None: Track 2 is at about 20M | All of it. [INFERENCE] (big-tech report): LoRA or GRPO on a 1B+ open model fits 24 GB; 1B from scratch needs the 4 GPUs |
| Publications, open source | Not shown by the repo | Track 3: one upstream PR | Peer-reviewed papers; degree; competition medals |
| Self-improving research loops | None | Last item: automated experiment loop with a pre-committed keep-or-reject rule | The scale and open-endedness the RSI postings describe |

## 7. What postings do not ask for

- **A named architecture.** No big-tech posting read names MoE, state-space models, diffusion LMs,
  multi-token prediction or Muon. The closest hits are "expert parallelism" (NVIDIA N1),
  "Trn-friendly architectures" (Amazon Am2) and "new architectures, optimizers" (Google G6). In the
  frontier scan, none of 46 names MoE. Architecture and attention work appears in 4 of 46
  postings (A14: "Optimizing the throughput of novel attention mechanisms"; A2: "such as long
  context support or novel architectures"), and OpenAI O1 is an architecture role.
- **Near-exceptions in China.** MiniMax and Moonshot name attention, MoE, KV cache, speculative
  decoding, sparse attention and low precision. DeepSeek names scaling laws and optimizers. These are
  structure and efficiency topics, not a required model family.
- **Tools by name.** No big-tech posting names Weights & Biases or MLflow, and the cross-check
  finds no tracking tool (reproducibility is named in 4 of 30). Mixed precision is named in 0 of 30
  there. None of the 46 frontier postings names Slurm, Ray, Triton, DeepSpeed, FSDP, Megatron or
  distillation; Ray appears in 0 of 34 Chinese postings.

Reading: the Track 2 comparison matches no checklist item. The postings do name the method it
exercises: ablations, baselines and statistical care (Anthropic A3 above). That is my reading, not a
claim any report makes.

## 8. Limits of the scan

- **Sample, not census.** Titles were filtered by keyword, long boards were capped at their first 50
  hits, and some boards could not be listed. Roles with unusual titles are missing.
- **Counts are hand tallies.** ±1 at frontier labs, ±2 in China, lower bounds for the startups group
  (snippets of up to about 800 characters). A skill counts once per posting, required or preferred.
- **Postings are not interviews.** Counts show what text says, not what is tested.
- **Open roles may not be open.** Some listings are old, four pages were dead at read time, and
  Chinese listing counts come from aggregators. DeepSeek, Moonshot, Zhipu, StepFun, Xiaomi, Kuaishou
  and iFlytek text is T and may lag the official posting. Google and Meta pages show no dates.
- **Gaps in coverage.** Section 1 lists what was not read. The China tally has no SenseTime,
  Shanghai AI Lab, Huawei, Baichuan, 01.AI or BAAI text; the Western tally lacks Databricks, Writer,
  SSI and AI21, among others.
- **Mapping column.** "Shows today" comes from `docs/labs.md`, the README and the recipes, not from
  a fresh read of the code. "Tracks add" is a plan. Pay and visas were not checked.

## Can you answer these before running?

1. How many postings were read in full for the frontier-lab group, and how are its counts made?
2. Which two big-tech and startups numbers disagree between a report's text and its register?
3. Name two things Chinese postings state that Western postings mostly do not.
4. Which skills in the table does no planned track touch?
5. What is the report's evidence that no named architecture is required?
6. Why is a zero in a table cell weaker than it looks?

<details>
<summary>Answers</summary>

1. 46 (24 Anthropic, 22 OpenAI), counted by hand to ±1; a skill counts once per posting.
2. Big tech: the report's text says 43 in full plus 1 partial, but the register has 42 in full plus 1
   partial (43 rows). Startups: "about 9" full reads in the text, 15 in the register.
3. Degrees (本科, 硕士, 博士) and tool names (verl, slime, Megatron, SGLang, MinHash). Also
   competition medals and school rank.
4. GPU kernels, safety and red-teaming, models above 1B parameters, peer-reviewed publications.
5. No big-tech posting names MoE, state-space models, diffusion LMs, multi-token prediction or Muon.
   None of 46 frontier postings names MoE.
6. Postings were picked by title, boards were capped, and the big-tech report did not confirm its
   zeros with a full-text search.

</details>
