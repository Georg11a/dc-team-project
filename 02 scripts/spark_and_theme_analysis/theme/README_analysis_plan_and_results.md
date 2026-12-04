# AI and Work in Reddit Occupational Communities — Thematic & Semantic Analysis (RQ1, RQ3)

DS 7200 Final Project · analysis of the 26,343 posts labeled *relevant* (10 communities, Jan 2020 – Sep 30 2026)

---

## 0. 研究问题（按宽泛 AI 定义修订）

> **AI 定义**：AI 在本研究中取宽泛含义。生成式 AI 只是其中一部分。
> (1) **生成式 AI**：生成文本、代码、图像、音频或视频的系统（ChatGPT、Claude、Gemini、Copilot 等聊天机器人与大语言模型；AI 编程助手与智能体；根据医患对话起草病历或出院说明的 AI；图像、视频、语音生成器）。
> (2) **非生成式 AI**：识别、检测、分类、预测或推荐的系统（标记疑似肺结节的影像模型、根据生命体征预测病情恶化风险的模型、欺诈/异常检测、AI 简历筛选、语音或人脸识别）。
> (3) **类型未说明的 AI**：帖子提到 AI（如"医院想用 AI 取代我们"），但没说技术具体做什么。
> 帖子没有称为 AI 的普通软件与自动化（规则系统、脚本、宏、模板、表格公式）不算 AI。

| | 中文 | English (paper wording) |
|---|---|---|
| **RQ1** 讨论内容与职业差异 | Reddit 职业社区中出现了哪些关于 **AI（包括生成式 AI、非生成式 AI 及类型未说明的 AI）与工作**的讨论？哪些讨论跨职业共有，哪些具有职业特异性？ | What discussions of **AI and work — covering generative AI, non-generative AI, and AI of unspecified kind —** appear in Reddit occupational communities? Which are shared across occupations, and which are occupation-specific? |
| **RQ2** 分类器表现 | 分类器能多准确地识别这些讨论？哪个模型表现最好？ | How accurately can classifiers identify these discussions, and which model performs best? |
| **RQ3** 随时间的变化 | 将最佳模型应用于完整语料后，自 2020 年以来，各职业社区中关于 **AI 与工作**的讨论，其**数量**和**构成**（主题，以及所涉 AI 的类型）如何变化？ | After applying the best model to the full corpus, how have the **volume** and **composition** (themes and kinds of AI) of AI-and-work discussions in each community changed since 2020? |

---

## 1. 方法设计：借鉴了哪些论文、各做什么

| 步骤 | 做法 | 借鉴 |
|---|---|---|
| 统一主题空间 | 10 个社区**合并**拟合一个主题模型，再比较各社区的主题占比 | Qi (2023) 用 BERTopic 对多个 subreddit 建同一个主题空间再比较分布；"AI as a threat? Evidence from Reddit"（72 个职业论坛比较职业差异） |
| 分开"说什么"和"用什么词说" | 先用合并 LDA（02）——发现大多数主题只是在重新识别职业；再**屏蔽 643 个职业标记词**（03 中 Fightin' Words z>6 且该职业占 >60% 标准化用量）后重拟 LDA（04），得到跨职业的"AI 与工作"主题 | 结构主题模型 STM 的 topical prevalence / topical content 区分（Roberts et al. 2014） |
| 选 K | 留出集 log-perplexity、UMass 一致性、主题多样性（Dieng et al. 2020）+ 可解释性；K=12/20/30 敏感性 | 主题模型常规做法 |
| 主题命名 | 读每个主题的高概率词、高 lift 词和代表性帖子后命名（**需第二位成员复核**） | Qi (2023) 等人工标注主题的惯例；Braun & Clarke 反思性主题分析 |
| 共有 vs 特有 | 每个职业等权的主题占比 → 归一化熵（分布广度）+ 最大职业占比（集中度）→ shared / partly shared / occupation-specific；300 次 bootstrap 给出置信区间与分类稳定性 | — （透明的可复现规则） |
| 语义：同一主题，不同说法 | 在共有/部分共有主题内（主题占比 ≥25% 的帖子），用 Fightin' Words 比较各职业的框架词 | Monroe, Colaresi & Quinn (2008) 带信息先验的加权 log-odds；STM 的 topical content |
| 语义：AI 在各职业里指什么 | AI 词前后 ±6 词的搭配词按职业比较；Spark Word2Vec 近义词；社区中心向量余弦相似度 | 分布语义学 |
| 监督检验（满足课程模型要求） | 用文本预测帖子来自哪个社区：3 个模型、分层 80/20、3 折 CV、各类指标、混淆矩阵、敏感性分析 | DeVito et al. (2025) 用作者类别分类区分教师与学生的讨论 |
| AI 类型 | 透明词典规则标记生成式/非生成式/两者/未说明；**导出 313 条分层样本供人工编码验证** | — |

**可选增强（在 Rivanna GPU 上）**：sentence-transformer 嵌入 + BERTopic 做稳健性检验；用开源 LLM 跑 TopicGPT（Pham et al. 2024）或 LLooM（Lam et al. CHI 2024）式的主题归纳，再人工核查。本环境无法下载 HuggingFace 模型，所以这里用 Spark 自带的 LDA 与 Word2Vec。

### DS 7200 要求对照

| 要求 | 本分析中的位置 |
|---|---|
| PySpark + ipynb，文件名含任务 | `nb01_preprocess_aitype` … `nb06_community_classifier`（每个文件开头写明任务） |
| 1. 导入与预处理 | nb01：清洗、AI 词归一化、分词、停用词、长度特征、过滤短帖、截断长帖、AI 类型特征 |
| 2. 划分/抽样 | nb02 LDA 80/20 留出；nb06 分层 80/20 train/test，类别权重只在训练集计算 |
| 3. EDA ≥2 图 | 体量随时间、AI 类型构成、主题×社区热力图、语义相似度 |
| 4. ≥3 个模型、pipeline | nb06：基准 LR（主题+长度 19 个特征）、弹性网 LR（TF-IDF）、随机森林；Spark Pipeline |
| 5. 评估与比较 | accuracy、宏/加权 P/R/F1、宏 AUROC（OvR）、混淆矩阵、冠军模型超参数敏感性 |
| K 折 CV | nb06 3 折 CV；nb02/04 K 选择 |

注意：课程的"主分类任务"在你们的 **RQ2 相关性分类器**（RoBERTa 等）那部分；这份数据只有 relevant=1，没法做 RQ2。nb06 的社区分类器是 RQ1 的定量补充，同时也满足一组完整的建模要求。

---

## 2. 主要结果

### 2.1 数据

* 26,343 条帖子；26,281 条可用于主题模型（≥5 个内容词）。Software 两个社区占 35%，medicine 仅 420 条——所以所有比较都**按社区/职业等权**。
* 6 个职业：Software（cscareerquestions、ExperiencedDevs）、Accounting、Design（graphic_design、UXDesign）、Law（Lawyertalk、LawFirm）、Teaching（Teachers）、Medicine（nursing、medicine）。

### 2.2 原始主题空间主要由职业组织

| 模型 | 职业特有主题比例 | 特有主题占全部词量 |
|---|---|---|
| 合并 LDA K=12 | 75% | 81% |
| 合并 LDA K=20 | 55% | 69% |
| 合并 LDA K=30 | 43% | 60% |
| **屏蔽职业词后的主题 LDA K=18** | **22%** | **29%** |

不屏蔽领域词时，主题基本是"会计主题""教师主题"……，这个结论在不同 K 下都成立。屏蔽之后才出现跨职业的 AI 与工作主题。

### 2.3 18 个主题：共有 vs 职业特有（职业等权）

| 类别 | 主题（总体占比；最高职业） |
|---|---|
| **共有**（分布均匀，6 个职业都达到平均水平的一半以上） | 技艺、真实性与人类工作的价值（5.8%；Design 最高）· 失业焦虑、裁员与士气（5.4%；Accounting/Software）· 面试与评估中的 AI（2.9%） |
| **部分共有**（2–3 个职业集中） | 职业选择、学位与行业前途（13.2%；Accounting、Software、Design、Medicine 高，Law/Teaching 低）· 求助、研究招募与工具推广（10.5%）· 角色、组织与职业转型（8.1%）· 把 AI 智能体/系统接入工作流（5.7%）· 试用生成式工具与提示词（4.9%；Design）· AI 经济：公司、投资与替代（3.9%）· 求职与招聘中的 AI（3.0%）· 文件、表格与流程操作（2.5%）· 伦理、法律与公共争议（2.1%；Law、Medicine）· 审查与测试 AI 生成的产出（1.4%）· 关于 AI 的新闻、研究与问卷（1.4%） |
| **职业特有**（一个职业占 ≥40%） | 滥用、作弊与 AI 使用冲突（10.7%；**Teaching** 36%）· 与 AI 一起工作：效率、依赖与去技能化（10.1%；**Software** 21%）· 工具选购、定价与自建工具（5.4%；**Law**，稳定性 54%，临界）· 工作场所政策、培训与安全（3.0%；**Medicine**，稳定性 69%） |

"失业焦虑"的类别在 bootstrap 中只有 51% 稳定（在共有和部分共有之间摇摆），报告时应写成"大体共有"。

### 2.4 语义：同一个主题，各职业怎么说（Fightin' Words，屏蔽职业词后）

* **失业焦虑**：Software → layoffs、bubble、agents；Accounting → **offshoring、outsourcing、automation**、busy（season）；Design → clients、agency、marketing、content；Law → partner、fee、staff；Medicine → anxiety、depressed、union、scheduling。
  → 威胁来源不同：程序员谈 AI 泡沫与裁员，会计把 AI 与**离岸外包**放在一起谈，设计师谈客户与代理公司压价，医疗谈工会与排班。
* **职业前途**：Accounting → offshoring、entry（level）、automation、outsourcing；Design → marketing、media、creativity；Medicine → wfh、stability、unstable。
* **把 AI 接入工作流**：Software → agent、tests、context、production、api；Accounting → manual、data entry、month（-end close）、reports；Design → users、interface、screens、journey（为 AI 产品做设计）；Law → calls、leads、intake、follow（-up）、compliance；Medicine → notes、typing、rounds、shift（病历/环境记录 scribe）。
* **技艺与人类工作的价值**：Software → hype、bubble；Design → craft、clients、agency；Teaching → reading、writing、cheating；Medicine → reasoning、notes。
* **AI 词附近的搭配词**：Software → code/coding；Accounting → tax、audit、excel、automation、offshoring；Design → image/images、ui；Law → drafting、documents、case、client；Teaching → assignments、writing、students；Medicine → notes、clinical、patient。AI 在每个职业里附着在各自的**核心工作对象**上。
* **Word2Vec**：`replace` 的近邻包括 augmentation、eliminate、disrupted、doomers——"替代 vs 增强"是同一个语义场；`slop` 的近邻是 garbage、generated、prs（pull requests）。
* **社区语义相似度**（去均值后的 Word2Vec 中心向量余弦）：同职业的社区最近（nursing–medicine 0.61，两个 Software 社区 0.51）；cscareerquestions 与两个法律社区最远（约 −0.6）；UXDesign 与 ExperiencedDevs 相当接近（0.40）。

### 2.5 AI 类型（词典第一轮，需人工验证）

* 全体：类型未说明 59.6%、生成式 37.6%、两者 1.3%、非生成式 1.5%。
* 生成式比例最高：ExperiencedDevs 58%、medicine 48%；最低：Accounting 23%、nursing 25%（这两个社区多谈泛化的"AI/自动化"）。
* 非生成式最常见于 medicine（4.3%，如影像、风险预测、语音识别）、nursing、Accounting、Teachers（AI 检测器）。
* 时间上：2022H1 生成式词只占 6%，2022H2（ChatGPT 发布）跳到 36%，2023H1 峰值 47%，此后稳定在 38–41%。

### 2.6 RQ3：数量与构成随时间的变化

* **数量**：所有社区 2023 年起大增。2026 年（年化）：cscareerquestions ≈3,100、Accounting ≈2,040、ExperiencedDevs ≈1,830、UXDesign ≈1,560、Teachers ≈1,380、graphic_design ≈1,100（**唯一在 2026 年下降的社区**，2025 年为 1,291）、Lawyertalk ≈720。
* **构成（2023H1 → 2026H1，6 个职业都同向）**："把 AI 智能体/系统接入工作流"在所有 6 个职业上升（Law +9.8、Accounting +8.3、Design +6.9、Medicine +5.8、Software +4.3、Teaching +2.8 个百分点）；"求助、问卷与工具推广"在全部 6 个职业下降（Law −11.5、Medicine −7.1、Accounting −5.7）。即讨论从**试探与找工具**转向**整合进日常工作**。
* Software：职业前途 −16.6 pp，与 AI 一起工作（效率/依赖/去技能化）+18.5 pp——从"这行还能进吗"转向"每天怎么和 AI 一起写代码"。
* Design：试用生成式工具 −6.8 pp，技艺与价值 +4.8 pp。Teaching：作弊冲突 −4.2 pp（但 2026H1 仍占该社区 38%，是第一大主题）。Law、Medicine：滥用/冲突上升（+7.4、+3.5；如律师因 AI 虚构引用被处罚）。

### 2.7 监督检验：社区之间有多可区分（测试集，5,163 条）

| 模型 | Accuracy | 宏 F1 | 加权 F1 | 宏 AUROC | 职业层面 Accuracy |
|---|---|---|---|---|---|
| 基准 LR（18 个主题占比 + 长度） | 0.406 | 0.328 | 0.413 | 0.801 | 0.532 |
| **弹性网 LR（TF-IDF，λ=0.01，α=0.5）— 冠军** | **0.772** | **0.735** | **0.775** | **0.965** | **0.902** |
| 随机森林（1,000 个选定词 + 主题，200 棵树，深度 20） | 0.745 | 0.714 | 0.746 | 0.963 | 0.885 |

* 只用主题占比很难分辨社区（41%）→ **主题层面高度共享**；加上具体用词就能分辨（77%）→ **差异主要在词汇与框架，而不在主题本身**。这与 2.2–2.4 一致。
* 社区层面 77% vs 职业层面 90%：错误大部分在同职业的两个社区之间（LawFirm F1 0.51、Lawyertalk 0.62、ExperiencedDevs 0.62）。Teachers（0.94）、graphic_design（0.88）、Accounting（0.86）最独特。
* 敏感性：冠军 LR 在 λ=0.2、α=0.5 时 CV 加权 F1 从 0.78 跌到 0.44（过度稀疏）；α=0 时对 λ 不敏感（0.73–0.77）。

### 2.8 数据质量提醒（未删除，需团队决定）

* 1,725 条（6.5%）文本中**没有任何明确的 AI 词**（多为 RoBERTa 判定的相关），值得抽查。
* graphic_design 中约 314 条疑似是 **Adobe Illustrator 的 ".ai" 文件格式**而非人工智能（如"Is it ok to save illustrator files as PDF?"），清单见 `out/audit_illustrator_file_sense.csv`。
* 473 条为跨社区转帖/重复（222 个不同文本）。

---

## 3. 局限

* LDA 与 Word2Vec 是词袋/浅层语义；主题标签是我读代表帖后写的初稿，应由第二位成员复核。
* AI 类型是词典规则，非生成式类别召回率可能偏低；请先用 `out/aitype_validation_sample.csv`（313 条）人工编码，报告 precision/recall 后再在论文中写比例。
* 2026 只有 9 个月（年化处理）；2020–2022 样本小，构成分析从 2023H1 开始。
* 主题占比是"词的比例"，不是"帖子数"。

## 4. 文件

| 文件 | 内容 |
|---|---|
| `nb01_preprocess_aitype.ipynb` | 导入、清洗、分词、AI 类型标记、验证样本 |
| `nb02_topic_model_lda.ipynb` | 合并 LDA，K 选择，K=12/20/30 |
| `nb03_distinctive_words.ipynb` | Fightin' Words（社区/职业），职业标记词表 |
| `nb04_theme_model_masked.ipynb` | 屏蔽职业词后的主题 LDA（K=18） |
| `nb05_shared_vs_specific_semantics.ipynb` | 共有/特有分类、框架词、AI 搭配词、Word2Vec、时间变化、数据审计 |
| `nb06_community_classifier.ipynb` | 3 个模型、CV、测试集评估、混淆矩阵、敏感性 |
| `out/*.csv` | 所有结果表 |
| `fig/*.png` | 论文图 |
| `run_all_notebooks.sh` | 按顺序执行全部 notebook（数据放在 `data/`；全流程约 25 分钟，2 核） |
| `requirements.txt` | 依赖 |

## References

* Braun, V., & Clarke, V. (2006). Using thematic analysis in psychology. *Qualitative Research in Psychology*.
* DeVito et al. (2025). Unpacking Generative AI in Education: Teacher and Student Perspectives… *IEEE Transactions on Computational Social Systems* (arXiv:2506.16412).
* Dieng, A. B., Ruiz, F. J. R., & Blei, D. M. (2020). Topic modeling in embedding spaces. *TACL*.
* Grootendorst, M. (2022). BERTopic. arXiv:2203.05794.
* Lam, M. S., et al. (2024). Concept Induction: Analyzing Unstructured Text with High-Level Concepts Using LLooM. *CHI 2024*.
* Monroe, B. L., Colaresi, M. P., & Quinn, K. M. (2008). Fightin' Words. *Political Analysis* 16(4), 372–403.
* Pham, C. M., et al. (2024). TopicGPT: A Prompt-based Topic Modeling Framework. *NAACL 2024*.
* Qi, W. (2023). Excitements and Concerns in the Post-ChatGPT Era: Deciphering Public Perception of AI through Social Media Analysis. arXiv:2307.05809.
* Roberts, M. E., et al. (2014). Structural topic models for open-ended survey responses. *AJPS*.
* "AI as a threat?: Evidence from Reddit" (2025). APSA Preprints.
