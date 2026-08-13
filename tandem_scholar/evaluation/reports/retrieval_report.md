# Retrieval-Side Evaluation Report

Dataset: `questions.jsonl` — 49 questions | modes: vector, bm25, hybrid(0.25), hybrid(0.5), hybrid(0.75) | K: [3, 5]

> Two granularities: **chunk-level** (golden_chunk_ids vs retrieved chunks) and **paper-level** (golden_paper_ids vs retrieved papers, dedup preserving order). Chunk-level is strict; paper-level reveals whether the right papers are found even when the exact chunk split differs (helps diagnose chunking effects).

## Chunk-level — Overall (all difficulties)
| Mode | **mrr** | **recall@3** | **recall@5** | **precision@3** | **precision@5** |
|---|---|---|---|---|---|
| vector | 0.217 | 0.194 | 0.265 | 0.102 | 0.078 |
| bm25 | 0.449 | 0.429 | 0.490 | 0.211 | 0.151 |
| hybrid(0.25) | 0.449 | 0.418 | 0.510 | 0.218 | 0.155 |
| hybrid(0.5) | 0.450 | 0.459 | 0.520 | 0.231 | 0.159 |
| hybrid(0.75) | 0.476 | 0.480 | 0.541 | 0.238 | 0.163 |

### Chunk-level — Easy
| Mode | **mrr** | **recall@3** | **recall@5** | **precision@3** | **precision@5** |
|---|---|---|---|---|---|
| vector | 0.220 | 0.286 | 0.500 | 0.095 | 0.100 |
| bm25 | 0.595 | 0.786 | 0.786 | 0.262 | 0.157 |
| hybrid(0.25) | 0.610 | 0.643 | 0.857 | 0.214 | 0.171 |
| hybrid(0.5) | 0.589 | 0.786 | 0.857 | 0.262 | 0.171 |
| hybrid(0.75) | 0.673 | 0.857 | 0.929 | 0.286 | 0.186 |

### Chunk-level — Medium
| Mode | **mrr** | **recall@3** | **recall@5** | **precision@3** | **precision@5** |
|---|---|---|---|---|---|
| vector | 0.377 | 0.275 | 0.300 | 0.183 | 0.120 |
| bm25 | 0.592 | 0.450 | 0.550 | 0.300 | 0.220 |
| hybrid(0.25) | 0.613 | 0.525 | 0.575 | 0.350 | 0.230 |
| hybrid(0.5) | 0.631 | 0.525 | 0.600 | 0.350 | 0.240 |
| hybrid(0.75) | 0.633 | 0.525 | 0.600 | 0.350 | 0.240 |

### Chunk-level — Hard
| Mode | **mrr** | **recall@3** | **recall@5** | **precision@3** | **precision@5** |
|---|---|---|---|---|---|
| vector | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| bm25 | 0.122 | 0.067 | 0.133 | 0.044 | 0.053 |
| hybrid(0.25) | 0.080 | 0.067 | 0.100 | 0.044 | 0.040 |
| hybrid(0.5) | 0.080 | 0.067 | 0.100 | 0.044 | 0.040 |
| hybrid(0.75) | 0.083 | 0.067 | 0.100 | 0.044 | 0.040 |

## Paper-level — Overall (all difficulties)
| Mode | **mrr** | **recall@3** | **recall@5** | **precision@3** | **precision@5** |
|---|---|---|---|---|---|
| vector | 0.582 | 0.622 | 0.663 | 0.299 | 0.290 |
| bm25 | 0.779 | 0.786 | 0.796 | 0.510 | 0.496 |
| hybrid(0.25) | 0.766 | 0.776 | 0.806 | 0.493 | 0.481 |
| hybrid(0.5) | 0.776 | 0.786 | 0.806 | 0.486 | 0.469 |
| hybrid(0.75) | 0.781 | 0.796 | 0.806 | 0.517 | 0.504 |

### Paper-level — Easy
| Mode | **mrr** | **recall@3** | **recall@5** | **precision@3** | **precision@5** |
|---|---|---|---|---|---|
| vector | 0.571 | 0.714 | 0.714 | 0.381 | 0.375 |
| bm25 | 0.821 | 0.929 | 0.929 | 0.571 | 0.565 |
| hybrid(0.25) | 0.774 | 0.929 | 0.929 | 0.583 | 0.568 |
| hybrid(0.5) | 0.774 | 0.929 | 0.929 | 0.560 | 0.544 |
| hybrid(0.75) | 0.821 | 0.929 | 0.929 | 0.619 | 0.613 |

### Paper-level — Medium
| Mode | **mrr** | **recall@3** | **recall@5** | **precision@3** | **precision@5** |
|---|---|---|---|---|---|
| vector | 0.777 | 0.900 | 0.950 | 0.342 | 0.311 |
| bm25 | 0.825 | 0.900 | 0.900 | 0.558 | 0.535 |
| hybrid(0.25) | 0.925 | 0.950 | 0.950 | 0.558 | 0.527 |
| hybrid(0.5) | 0.925 | 0.950 | 0.950 | 0.542 | 0.513 |
| hybrid(0.75) | 0.900 | 0.950 | 0.950 | 0.542 | 0.516 |

### Paper-level — Hard
| Mode | **mrr** | **recall@3** | **recall@5** | **precision@3** | **precision@5** |
|---|---|---|---|---|---|
| vector | 0.333 | 0.167 | 0.233 | 0.167 | 0.182 |
| bm25 | 0.678 | 0.500 | 0.533 | 0.389 | 0.380 |
| hybrid(0.25) | 0.547 | 0.400 | 0.500 | 0.322 | 0.337 |
| hybrid(0.5) | 0.580 | 0.433 | 0.500 | 0.344 | 0.340 |
| hybrid(0.75) | 0.583 | 0.467 | 0.500 | 0.389 | 0.386 |

## Failure cases (hard questions with zero chunk-level recall)
### q35 — How do Nexus and CL4Det each improve performance through scheduling, and what performance outcomes are reporte
- golden papers: 2025__Shi 等__NexusProactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving, 2025__Zhang 等__Improving Multi-Model Anomaly Traffic Detection in MEC Networks With Large-Model- Powered Continuous
  - **vector**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Shi 等__NexusProactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving']
  - **bm25**: chunk_recall=0.00 | paper_recall=1.00 | top papers = ['2025__Kumar 等__Speculative Speculative Decoding', '2025__Shi 等__NexusProactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving', '2025__Yi 等__EdgeMoE Empowering Sparse Large Language Models on Mobile Devices']
  - **hybrid(0.25)**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Shi 等__NexusProactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving']
  - **hybrid(0.5)**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Shi 等__NexusProactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving']
  - **hybrid(0.75)**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Shi 等__NexusProactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving']
### q36 — How do the theoretical claims about backup speculators and batch size in the speculative-speculative-decoding 
- golden papers: 2025__Kumar 等__Speculative Speculative Decoding, Abramovich和Ashkenazi__SPEED-Bench A Unified and Diverse Benchmark for Speculative Decoding
  - **vector**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Huang 等__AdaSpec Adaptive Speculative Decoding for Fast, SLO-Aware Large Language Model Serving', '2025__Kumar 等__Speculative Speculative Decoding', '2025__Li 等__Nightjar Dynamic Adaptive Speculative Decoding for Large Language Models Serving']
  - **bm25**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Kumar 等__Speculative Speculative Decoding', '2025__Liu 等__Speculative Decoding Performance or Illusion', 'ceaa137fce916aba5c65fceb1309088b-Paper-Conference']
  - **hybrid(0.25)**: chunk_recall=0.00 | paper_recall=1.00 | top papers = ['2025__Kumar 等__Speculative Speculative Decoding', '2026__Wang 等__When RL Meets Adaptive Speculative Training A Unified Training-Serving System', 'Abramovich和Ashkenazi__SPEED-Bench A Unified and Diverse Benchmark for Speculative Decoding']
  - **hybrid(0.5)**: chunk_recall=0.00 | paper_recall=1.00 | top papers = ['2025__Kumar 等__Speculative Speculative Decoding', '2026__Wang 等__When RL Meets Adaptive Speculative Training A Unified Training-Serving System', 'Abramovich和Ashkenazi__SPEED-Bench A Unified and Diverse Benchmark for Speculative Decoding']
  - **hybrid(0.75)**: chunk_recall=0.00 | paper_recall=1.00 | top papers = ['2025__Kumar 等__Speculative Speculative Decoding', '2026__Wang 等__When RL Meets Adaptive Speculative Training A Unified Training-Serving System', 'Abramovich和Ashkenazi__SPEED-Bench A Unified and Diverse Benchmark for Speculative Decoding']
### q37 — How do the two proposed inference-acceleration approaches in these excerpts balance accuracy and computational
- golden papers: 2025__Jin 等__Efficient and Accurate Inference in Edge-Cloud Framework via Large and Small Model Collaboration, 2026__Liu 等__DART Diffusion-Inspired Speculative Decoding for Fast LLM Inference
  - **vector**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2023__Leviathan 等__Fast Inference from Transformers via Speculative Decoding', '2025__Husom 等__Sustainable LLM Inference for Edge AI Evaluating Quantized LLMs for Energy Efficiency, Output Accur', '2025__Liu 等__Speculative Decoding Performance or Illusion']
  - **bm25**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2025__Husom 等__Sustainable LLM Inference for Edge AI Evaluating Quantized LLMs for Energy Efficiency, Output Accur', '2025__Liu和Zhao__Enhancing Stability and Resource Efficiency in LLM Training for Edge-Assisted Mobile Systems', '2026__Hu 等__Memory in the Age of AI Agents']
  - **hybrid(0.25)**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2023__Leviathan 等__Fast Inference from Transformers via Speculative Decoding', '2025__Husom 等__Sustainable LLM Inference for Edge AI Evaluating Quantized LLMs for Energy Efficiency, Output Accur', '2025__Liu 等__Speculative Decoding Performance or Illusion']
  - **hybrid(0.5)**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2023__Leviathan 等__Fast Inference from Transformers via Speculative Decoding', '2025__Husom 等__Sustainable LLM Inference for Edge AI Evaluating Quantized LLMs for Energy Efficiency, Output Accur', '2025__Liu 等__Speculative Decoding Performance or Illusion']
  - **hybrid(0.75)**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2025__Husom 等__Sustainable LLM Inference for Edge AI Evaluating Quantized LLMs for Energy Efficiency, Output Accur', '2025__Liu和Zhao__Enhancing Stability and Resource Efficiency in LLM Training for Edge-Assisted Mobile Systems', '2025__Yang 等__Dynamic Early Exit in Reasoning Models']
### q38 — How does the multi-tier scheduling framework simplify the optimization of LLM processing delay, and what relat
- golden papers: 2025__Ma 等__Multi-Tier Multi-Node Scheduling of LLM for Collaborative AI Computing, Jiang 等__ThunderServe High-performance and Cost-efficient LLM Serving in Cloud Environments
  - **vector**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Jaillet 等__Online Scheduling for LLM Inference with KV Cache Constraints', '2025__Wang 等__LLM Serving Optimization with Variable Prefill and Decode Lengths', '2026__Gan 等__SageSched Efficient LLM Scheduling Confronting Demand Uncertainty and Hybridity']
  - **bm25**: chunk_recall=0.50 | paper_recall=1.00 | top papers = ['2025__Ma 等__Multi-Tier Multi-Node Scheduling of LLM for Collaborative AI Computing', '2026__Zhou__Position LLM Serving Needs Mathematical Optimization and Algorithmic Foundations, Not Just Heuristi', 'Jiang 等__ThunderServe High-performance and Cost-efficient LLM Serving in Cloud Environments']
  - **hybrid(0.25)**: chunk_recall=0.00 | paper_recall=1.00 | top papers = ['2025__Ma 等__Multi-Tier Multi-Node Scheduling of LLM for Collaborative AI Computing', '2025__Wang 等__LLM Serving Optimization with Variable Prefill and Decode Lengths', '2026__Zhou__Position LLM Serving Needs Mathematical Optimization and Algorithmic Foundations, Not Just Heuristi']
  - **hybrid(0.5)**: chunk_recall=0.00 | paper_recall=1.00 | top papers = ['2025__Ma 等__Multi-Tier Multi-Node Scheduling of LLM for Collaborative AI Computing', '2025__Wang 等__LLM Serving Optimization with Variable Prefill and Decode Lengths', '2026__Zhou__Position LLM Serving Needs Mathematical Optimization and Algorithmic Foundations, Not Just Heuristi']
  - **hybrid(0.75)**: chunk_recall=0.00 | paper_recall=1.00 | top papers = ['2025__Ma 等__Multi-Tier Multi-Node Scheduling of LLM for Collaborative AI Computing', '2025__Wang 等__LLM Serving Optimization with Variable Prefill and Decode Lengths', '2026__Zhou__Position LLM Serving Needs Mathematical Optimization and Algorithmic Foundations, Not Just Heuristi']
### q39 — How do the proposed edge-cloud collaboration methods in these papers combine a small local model with a remote
- golden papers: 2024__Hao 等__Hybrid SLM and LLM for Edge-Cloud Collaborative Inference, 2025__Ning 等__DSSD Efficient Edge-Device LLM Deployment and Collaborative Inference via Distributed Split Specula
  - **vector**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2025__Ye 等__Jupiter Fast and Resource-Efficient Collaborative Inference of Generative LLMs on Edge Devices', '2026__Li 等__FlexSpec Frozen Drafts Meet Evolving Targets in Edge-Cloud Collaborative LLM Speculative Decoding', 'Jiang 等__ThunderServe High-performance and Cost-efficient LLM Serving in Cloud Environments']
  - **bm25**: chunk_recall=0.50 | paper_recall=0.50 | top papers = ['2024__Hao 等__Hybrid SLM and LLM for Edge-Cloud Collaborative Inference', '2025__Jin 等__Efficient and Accurate Inference in Edge-Cloud Framework via Large and Small Model Collaboration', '2026__Zhang 等__Compact LLM Deployment and World Model Assisted Offloading in Mobile Edge Computing']
  - **hybrid(0.25)**: chunk_recall=0.50 | paper_recall=0.50 | top papers = ['2024__Hao 等__Hybrid SLM and LLM for Edge-Cloud Collaborative Inference', '2024__Yang 等__PerLLM Personalized Inference Scheduling with Edge-Cloud Collaboration for Diverse LLM Services', '2025__Jin 等__Efficient and Accurate Inference in Edge-Cloud Framework via Large and Small Model Collaboration']
  - **hybrid(0.5)**: chunk_recall=0.50 | paper_recall=0.50 | top papers = ['2024__Hao 等__Hybrid SLM and LLM for Edge-Cloud Collaborative Inference', '2024__Yang 等__PerLLM Personalized Inference Scheduling with Edge-Cloud Collaboration for Diverse LLM Services', '2025__Jin 等__Efficient and Accurate Inference in Edge-Cloud Framework via Large and Small Model Collaboration']
  - **hybrid(0.75)**: chunk_recall=0.50 | paper_recall=0.50 | top papers = ['2024__Hao 等__Hybrid SLM and LLM for Edge-Cloud Collaborative Inference', '2024__Yang 等__PerLLM Personalized Inference Scheduling with Edge-Cloud Collaboration for Diverse LLM Services', '2025__Jin 等__Efficient and Accurate Inference in Edge-Cloud Framework via Large and Small Model Collaboration']
### q40 — How do the vLLM-based speculative inference framework and the intra-GPU disaggregation approach proposed for p
- golden papers: 2025__Shi 等__NexusProactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving, 2025__Zhu 等__Speculative Inference with vLLM Optimizing Heterogeneous Computing in Training-Inference Integrated
  - **vector**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Li 等__SLED A Speculative LLM Decoding Framework for Efficient Edge Serving', '2025__Shi 等__NexusProactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving', 'Alej__Compiler-Assisted Speculative Decoding for Accelerated LLM Inference on Heterogeneous Edge Devices']
  - **bm25**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Husom 等__Sustainable LLM Inference for Edge AI Evaluating Quantized LLMs for Energy Efficiency, Output Accur', '2025__Shi 等__NexusProactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving', '2026__Basit 等__BiScale Energy-Efficient Disaggregated LLM Serving via Phase-Aware Placement and DVFS']
  - **hybrid(0.25)**: chunk_recall=0.50 | paper_recall=0.50 | top papers = ['2025__Husom 等__Sustainable LLM Inference for Edge AI Evaluating Quantized LLMs for Energy Efficiency, Output Accur', '2025__Wei 等__Ghidorah Fast LLM Inference on Edge with Speculative Decoding and Hetero-Core Parallelism', '2025__Zeng 等__H2O Heterogeneity-Aware Hierarchical Orchestration for Memory-Efficient on-Device LLM Inference']
  - **hybrid(0.5)**: chunk_recall=0.50 | paper_recall=0.50 | top papers = ['2025__Husom 等__Sustainable LLM Inference for Edge AI Evaluating Quantized LLMs for Energy Efficiency, Output Accur', '2025__Wei 等__Ghidorah Fast LLM Inference on Edge with Speculative Decoding and Hetero-Core Parallelism', '2025__Zeng 等__H2O Heterogeneity-Aware Hierarchical Orchestration for Memory-Efficient on-Device LLM Inference']
  - **hybrid(0.75)**: chunk_recall=0.50 | paper_recall=0.50 | top papers = ['2025__Husom 等__Sustainable LLM Inference for Edge AI Evaluating Quantized LLMs for Energy Efficiency, Output Accur', '2025__Wei 等__Ghidorah Fast LLM Inference on Edge with Speculative Decoding and Hetero-Core Parallelism', '2025__Zeng 等__H2O Heterogeneity-Aware Hierarchical Orchestration for Memory-Efficient on-Device LLM Inference']
### q41 — How does the speculative decoding mechanism described in the first paper compare with the focus of the second 
- golden papers: 2025__Yang 等__DSDE Dynamic Speculative Decoding with KLD Stability for Real-World Serving, Su 等__The Synergy of Speculative Decoding and Batching in Serving Large Language Models
  - **vector**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2023__Leviathan 等__Fast Inference from Transformers via Speculative Decoding', '2025__Huang 等__AdaSpec Adaptive Speculative Decoding for Fast, SLO-Aware Large Language Model Serving', '2026__Thomas 等__Dynamic Delayed Tree Expansion For Improved Multi-Path Speculative Decoding']
  - **bm25**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2024__Liu 等__Optimizing Speculative Decoding for Serving Large Language Models Using Goodput', '2025__Wang 等__Towards Efficient LLM Inference via Collective and Adaptive Speculative Decoding', '2026__Liu 等__DART Diffusion-Inspired Speculative Decoding for Fast LLM Inference']
  - **hybrid(0.25)**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2023__Leviathan 等__Fast Inference from Transformers via Speculative Decoding', '2025__Huang 等__AdaSpec Adaptive Speculative Decoding for Fast, SLO-Aware Large Language Model Serving', '2026__Chen 等__Make Every Draft Count Hidden State based Speculative Decoding']
  - **hybrid(0.5)**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2023__Leviathan 等__Fast Inference from Transformers via Speculative Decoding', '2025__Wang 等__Towards Efficient LLM Inference via Collective and Adaptive Speculative Decoding', '2026__Chen 等__Make Every Draft Count Hidden State based Speculative Decoding']
  - **hybrid(0.75)**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2024__Liu 等__Optimizing Speculative Decoding for Serving Large Language Models Using Goodput', '2025__Wang 等__Towards Efficient LLM Inference via Collective and Adaptive Speculative Decoding', '2026__Chen 等__Make Every Draft Count Hidden State based Speculative Decoding']
### q42 — Under KV-cache-constrained online scheduling, how does a request’s KV cache memory change from the prompt phas
- golden papers: 2025__Jaillet 等__Online Scheduling for LLM Inference with KV Cache Constraints, 2025__Wang 等__Adaptive Rescheduling in Prefill-Decode Disaggregated LLM Inference
  - **vector**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2023__Kwon 等__Efficient Memory Management for Large Language Model Serving with PagedAttention', '2025__Pang 等__Optimizing LLM Inference Throughput via Memory-aware and SLA-constrained Dynamic Batching', '2025__Wang 等__LLM Serving Optimization with Variable Prefill and Decode Lengths']
  - **bm25**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Wang 等__Adaptive Rescheduling in Prefill-Decode Disaggregated LLM Inference', '2025__Wu 等__Arrow Adaptive Scheduling Mechanisms for Disaggregated LLM Inference Architecture', '2025__Zheng 等__BucketServe Bucket-Based Dynamic Batching for Smart and Efficient LLM Inference Serving']
  - **hybrid(0.25)**: chunk_recall=0.50 | paper_recall=1.00 | top papers = ['2025__Jaillet 等__Online Scheduling for LLM Inference with KV Cache Constraints', '2025__Wang 等__Adaptive Rescheduling in Prefill-Decode Disaggregated LLM Inference', '2026__Zhou__Position LLM Serving Needs Mathematical Optimization and Algorithmic Foundations, Not Just Heuristi']
  - **hybrid(0.5)**: chunk_recall=0.50 | paper_recall=1.00 | top papers = ['2025__Jaillet 等__Online Scheduling for LLM Inference with KV Cache Constraints', '2025__Wang 等__Adaptive Rescheduling in Prefill-Decode Disaggregated LLM Inference', '2026__Zhou__Position LLM Serving Needs Mathematical Optimization and Algorithmic Foundations, Not Just Heuristi']
  - **hybrid(0.75)**: chunk_recall=0.50 | paper_recall=1.00 | top papers = ['2025__Jaillet 等__Online Scheduling for LLM Inference with KV Cache Constraints', '2025__Wang 等__Adaptive Rescheduling in Prefill-Decode Disaggregated LLM Inference', '2026__Zhou__Position LLM Serving Needs Mathematical Optimization and Algorithmic Foundations, Not Just Heuristi']
### q43 — How do the DREAM framework and the Chiron system differ in their approaches to improving LLM efficiency, and w
- golden papers: 2025__Hu 等__DREAM Drafting with Refined Target Features and Entropy-Adaptive Cross-Attention Fusion for Multimo, 2025__Patke 等__Hierarchical Autoscaling for Large Language Model Serving with Chiron
  - **vector**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2024__Guldogan 等__Multi-Bin Batching for Increasing LLM Inference Throughput', '2025__Huang 等__AdaSpec Adaptive Speculative Decoding for Fast, SLO-Aware Large Language Model Serving', '2025__Patke 等__Hierarchical Autoscaling for Large Language Model Serving with Chiron']
  - **bm25**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2024__Chen 等__Adaptive Layer Splitting for Wireless LLM Inference in Edge Computing A Model-Based Reinforcement L', '2025__Hu 等__DREAM Drafting with Refined Target Features and Entropy-Adaptive Cross-Attention Fusion for Multimo', '2025__Ye 等__Jupiter Fast and Resource-Efficient Collaborative Inference of Generative LLMs on Edge Devices']
  - **hybrid(0.25)**: chunk_recall=0.00 | paper_recall=1.00 | top papers = ['2024__Guldogan 等__Multi-Bin Batching for Increasing LLM Inference Throughput', '2025__Hu 等__DREAM Drafting with Refined Target Features and Entropy-Adaptive Cross-Attention Fusion for Multimo', '2025__Huang 等__AdaSpec Adaptive Speculative Decoding for Fast, SLO-Aware Large Language Model Serving']
  - **hybrid(0.5)**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2024__Guldogan 等__Multi-Bin Batching for Increasing LLM Inference Throughput', '2025__Hu 等__DREAM Drafting with Refined Target Features and Entropy-Adaptive Cross-Attention Fusion for Multimo', '2025__Huang 等__AdaSpec Adaptive Speculative Decoding for Fast, SLO-Aware Large Language Model Serving']
  - **hybrid(0.75)**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2024__Chen 等__Adaptive Layer Splitting for Wireless LLM Inference in Edge Computing A Model-Based Reinforcement L', '2025__Hu 等__DREAM Drafting with Refined Target Features and Entropy-Adaptive Cross-Attention Fusion for Multimo', '2025__Ye 等__Jupiter Fast and Resource-Efficient Collaborative Inference of Generative LLMs on Edge Devices']
### q44 — How does Orca’s analysis of fine-grained batching for Transformer-based models compare with GreenLLM’s approac
- golden papers: 2025__Shi 等__Disaggregated Speculative Decoding for Carbon-Efficient LLM Serving, Yu 等__Orca A Distributed Serving System for Transformer-Based Generative Models
  - **vector**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2023__Kwon 等__Efficient Memory Management for Large Language Model Serving with PagedAttention', '2025__Li 等__Nightjar Dynamic Adaptive Speculative Decoding for Large Language Models Serving', 'Yu 等__Orca A Distributed Serving System for Transformer-Based Generative Models']
  - **bm25**: chunk_recall=0.50 | paper_recall=1.00 | top papers = ['2023__Kwon 等__Efficient Memory Management for Large Language Model Serving with PagedAttention', '2025__Shi 等__Disaggregated Speculative Decoding for Carbon-Efficient LLM Serving', 'Yu 等__Orca A Distributed Serving System for Transformer-Based Generative Models']
  - **hybrid(0.25)**: chunk_recall=0.00 | paper_recall=1.00 | top papers = ['2023__Kwon 等__Efficient Memory Management for Large Language Model Serving with PagedAttention', '2025__Shi 等__Disaggregated Speculative Decoding for Carbon-Efficient LLM Serving', 'Yu 等__Orca A Distributed Serving System for Transformer-Based Generative Models']
  - **hybrid(0.5)**: chunk_recall=0.00 | paper_recall=1.00 | top papers = ['2023__Kwon 等__Efficient Memory Management for Large Language Model Serving with PagedAttention', '2025__Shi 等__Disaggregated Speculative Decoding for Carbon-Efficient LLM Serving', 'Yu 等__Orca A Distributed Serving System for Transformer-Based Generative Models']
  - **hybrid(0.75)**: chunk_recall=0.00 | paper_recall=1.00 | top papers = ['2023__Kwon 等__Efficient Memory Management for Large Language Model Serving with PagedAttention', '2025__Shi 等__Disaggregated Speculative Decoding for Carbon-Efficient LLM Serving', 'Yu 等__Orca A Distributed Serving System for Transformer-Based Generative Models']
### q45 — How do EdgeShard and MMSL each support LLM inference on distributed edge/cloud resources, and what performance
- golden papers: 2025__Ma 等__Multi-Tier Multi-Node Scheduling of LLM for Collaborative AI Computing, 2025__Zhang 等__EdgeShard Efficient LLM Inference via Collaborative Edge Computing
  - **vector**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Hosseinzadeh和Khamfroush__DILEMMA Joint LLM Quantization and Distributed LLM Inference Over Edge Computing Systems', '2025__Zhang 等__EdgeShard Efficient LLM Inference via Collaborative Edge Computing']
  - **bm25**: chunk_recall=0.50 | paper_recall=1.00 | top papers = ['2025__Ma 等__Multi-Tier Multi-Node Scheduling of LLM for Collaborative AI Computing', '2025__Zhang 等__EdgeShard Efficient LLM Inference via Collaborative Edge Computing']
  - **hybrid(0.25)**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Zhang 等__EdgeShard Efficient LLM Inference via Collaborative Edge Computing', '2026__Li 等__WISP Waste- and Interference-Suppressed Distributed Speculative LLM Serving at the Edge via Dynamic']
  - **hybrid(0.5)**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Zhang 等__EdgeShard Efficient LLM Inference via Collaborative Edge Computing', '2026__Li 等__WISP Waste- and Interference-Suppressed Distributed Speculative LLM Serving at the Edge via Dynamic']
  - **hybrid(0.75)**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Zhang 等__EdgeShard Efficient LLM Inference via Collaborative Edge Computing', '2026__Li 等__WISP Waste- and Interference-Suppressed Distributed Speculative LLM Serving at the Edge via Dynamic']
### q46 — How do the SUN and PerLLM papers propose to improve the efficiency of LLM inference, and in what ways do their
- golden papers: 2024__Yang 等__PerLLM Personalized Inference Scheduling with Edge-Cloud Collaboration for Diverse LLM Services, 2026__Woo 等__SUN Shared Use of Next-token Prediction for Efficient Multi-LLM Disaggregated Serving
  - **vector**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2024__Guldogan 等__Multi-Bin Batching for Increasing LLM Inference Throughput', '2025__Hosseinzadeh和Khamfroush__DILEMMA Joint LLM Quantization and Distributed LLM Inference Over Edge Computing Systems', '2025__Huang 等__AdaSpec Adaptive Speculative Decoding for Fast, SLO-Aware Large Language Model Serving']
  - **bm25**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2024__Yang 等__PerLLM Personalized Inference Scheduling with Edge-Cloud Collaboration for Diverse LLM Services', 'Shah 等__FlashAttention-3 Fast and Accurate Attention with Asynchrony and Low-precision']
  - **hybrid(0.25)**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2024__Guldogan 等__Multi-Bin Batching for Increasing LLM Inference Throughput', '2025__Hosseinzadeh和Khamfroush__DILEMMA Joint LLM Quantization and Distributed LLM Inference Over Edge Computing Systems', '2025__Huang 等__AdaSpec Adaptive Speculative Decoding for Fast, SLO-Aware Large Language Model Serving']
  - **hybrid(0.5)**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2024__Guldogan 等__Multi-Bin Batching for Increasing LLM Inference Throughput', '2024__Yang 等__PerLLM Personalized Inference Scheduling with Edge-Cloud Collaboration for Diverse LLM Services', '2025__Hosseinzadeh和Khamfroush__DILEMMA Joint LLM Quantization and Distributed LLM Inference Over Edge Computing Systems']
  - **hybrid(0.75)**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2024__Yang 等__PerLLM Personalized Inference Scheduling with Edge-Cloud Collaboration for Diverse LLM Services', 'Shah 等__FlashAttention-3 Fast and Accurate Attention with Asynchrony and Low-precision']
### q47 — How do Chen et al. and Husom et al. approach efficient inference on edge devices, and what methods or models d
- golden papers: 2025__Chen 等__Fast Multimodal Edge Inference via Selective Feature Distillation, 2025__Husom 等__Sustainable LLM Inference for Edge AI Evaluating Quantized LLMs for Energy Efficiency, Output Accur
  - **vector**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2024__Xie 等__Collaborative Inference for Large Models with Task Offloading and Early Exiting', '2025__Liu 等__Speculative Decoding Performance or Illusion', '2025__Ye 等__Jupiter Fast and Resource-Efficient Collaborative Inference of Generative LLMs on Edge Devices']
  - **bm25**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Husom 等__Sustainable LLM Inference for Edge AI Evaluating Quantized LLMs for Energy Efficiency, Output Accur', '2025__Ning 等__DSSD Efficient Edge-Device LLM Deployment and Collaborative Inference via Distributed Split Specula']
  - **hybrid(0.25)**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2024__Xie 等__Collaborative Inference for Large Models with Task Offloading and Early Exiting', '2025__Husom 等__Sustainable LLM Inference for Edge AI Evaluating Quantized LLMs for Energy Efficiency, Output Accur', '2025__Ye 等__Jupiter Fast and Resource-Efficient Collaborative Inference of Generative LLMs on Edge Devices']
  - **hybrid(0.5)**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2024__Xie 等__Collaborative Inference for Large Models with Task Offloading and Early Exiting', '2025__Husom 等__Sustainable LLM Inference for Edge AI Evaluating Quantized LLMs for Energy Efficiency, Output Accur', '2025__Ye 等__Jupiter Fast and Resource-Efficient Collaborative Inference of Generative LLMs on Edge Devices']
  - **hybrid(0.75)**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2025__Husom 等__Sustainable LLM Inference for Edge AI Evaluating Quantized LLMs for Energy Efficiency, Output Accur', '2026__McDanel 等__MoE-Spec Expert Budgeting for Efficient Speculative Decoding']
### q48 — Two papers propose different ways to reduce LLM inference cost: one schedules decoding requests by separating 
- golden papers: 2024__McDanel__AMUSD Asynchronous Multi-Device Speculative Decoding for LLM Acceleration, 2026__Cho 等__PASCAL A Phase-Aware Scheduling Algorithm for Serving Reasoning-based Large Language Models
  - **vector**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2025__Huang 等__AdaSpec Adaptive Speculative Decoding for Fast, SLO-Aware Large Language Model Serving', '2025__Li 等__Semi-Clairvoyant Scheduling of Speculative Decoding Requests to Minimize LLM Inference Latency', '2026__Chen 等__Make Every Draft Count Hidden State based Speculative Decoding']
  - **bm25**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2024__Zhao 等__Edge and Terminal Cooperation Enabled LLM Deployment Optimization in Wireless Network', '2025__Hu 等__DREAM Drafting with Refined Target Features and Entropy-Adaptive Cross-Attention Fusion for Multimo', '2025__Li 等__Semi-Clairvoyant Scheduling of Speculative Decoding Requests to Minimize LLM Inference Latency']
  - **hybrid(0.25)**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2025__Li 等__Semi-Clairvoyant Scheduling of Speculative Decoding Requests to Minimize LLM Inference Latency', '2025__Zhang 等__EdgeShard Efficient LLM Inference via Collaborative Edge Computing', '2026__Liu 等__DART Diffusion-Inspired Speculative Decoding for Fast LLM Inference']
  - **hybrid(0.5)**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2025__Li 等__Semi-Clairvoyant Scheduling of Speculative Decoding Requests to Minimize LLM Inference Latency', '2025__Zhang 等__EdgeShard Efficient LLM Inference via Collaborative Edge Computing', '2026__Liu 等__DART Diffusion-Inspired Speculative Decoding for Fast LLM Inference']
  - **hybrid(0.75)**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2025__Li 等__Semi-Clairvoyant Scheduling of Speculative Decoding Requests to Minimize LLM Inference Latency', '2025__Zhang 等__EdgeShard Efficient LLM Inference via Collaborative Edge Computing', '2026__Liu 等__DART Diffusion-Inspired Speculative Decoding for Fast LLM Inference']
### q49 — In wireless-informed distributed speculative decoding and in agent-harness engineering, what mechanisms are us
- golden papers: 2026__Liu 等__WISV Wireless-Informed Semantic Verification for Distributed Speculative Decoding in Device-Edge LL, 50714_Agent_Harness_Engineerin
  - **vector**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2025__Chen 等__Towards Edge General Intelligence via Large Language Models Opportunities and Challenges', '2026__Hu 等__Memory in the Age of AI Agents']
  - **bm25**: chunk_recall=0.00 | paper_recall=0.50 | top papers = ['2026__Hu 等__Memory in the Age of AI Agents', '50714_Agent_Harness_Engineerin']
  - **hybrid(0.25)**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2024__Xu 等__When Large Language Model Agents Meet 6G Networks Perception, Grounding, and Alignment', '2026__Hu 等__Memory in the Age of AI Agents']
  - **hybrid(0.5)**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2026__Hu 等__Memory in the Age of AI Agents', 'Venkatesha 等__Fast and Cost-effective Speculative Edge-Cloud Decoding with Early Exits']
  - **hybrid(0.75)**: chunk_recall=0.00 | paper_recall=0.00 | top papers = ['2026__Hu 等__Memory in the Age of AI Agents', 'Venkatesha 等__Fast and Cost-effective Speculative Edge-Cloud Decoding with Early Exits']

## LaTeX tables (copy into manuscript.tex)
```latex
%% Chunk-level
\begin{table}[ht]
\centering
\small
\begin{tabular}{lccccc}
\toprule
Mode & mrr & recall@3 & recall@5 & precision@3 & precision@5 \\
\midrule
vector & 0.217 & 0.194 & 0.265 & 0.102 & 0.078 \\
bm25 & 0.449 & 0.429 & 0.490 & 0.211 & 0.151 \\
hybrid(0.25) & 0.449 & 0.418 & 0.510 & 0.218 & 0.155 \\
hybrid(0.5) & 0.450 & 0.459 & 0.520 & 0.231 & 0.159 \\
hybrid(0.75) & 0.476 & 0.480 & 0.541 & 0.238 & 0.163 \\
\bottomrule
\end{tabular}
\caption{Retrieval metrics, metrics level (difficulties: all).}
\label{tab:retrieval_chunk}
\end{table}
%% Paper-level
\begin{table}[ht]
\centering
\small
\begin{tabular}{lccccc}
\toprule
Mode & mrr & recall@3 & recall@5 & precision@3 & precision@5 \\
\midrule
vector & 0.582 & 0.622 & 0.663 & 0.299 & 0.290 \\
bm25 & 0.779 & 0.786 & 0.796 & 0.510 & 0.496 \\
hybrid(0.25) & 0.766 & 0.776 & 0.806 & 0.493 & 0.481 \\
hybrid(0.5) & 0.776 & 0.786 & 0.806 & 0.486 & 0.469 \\
hybrid(0.75) & 0.781 & 0.796 & 0.806 & 0.517 & 0.504 \\
\bottomrule
\end{tabular}
\caption{Retrieval metrics, paper-metrics level (difficulties: all).}
\label{tab:retrieval_paper}
\end{table}
```
