# LLM multi-agent BWM - results

Provider: DeepSeek API | model: `deepseek-v4-pro` | records: 252 | rounds: 3

## Headline numbers (compare with the paper's abstract)
- Top dimension: **Transaction Security and Trust** (w = 0.345); 2nd: AI Recommendation Effectiveness (w = 0.226)
- Top-3 global sub-criteria: Personal Data Protection (G=0.1629), Conversion Contribution (G=0.1046), Dispute Resolution Assurance (G=0.0701)
- Aggregated Level-1 xi* = 0.039; individual xi*: mean L1 = 0.028, mean L2 = 0.027, max = 0.099; 100.0% of judgments <= threshold
- Max inter-round CV = 19.20% ; min Spearman rho between groups = 0.657
- Sensitivity: top-5 rank reversals under +-10% = 1, under +-20% = 4

## Table 3 - inter-round stability (Level 1)
| code | dimension | round_1 | round_2 | round_3 | mean | sd | cv_pct | final_weight | stability | tier |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 | AI Recommendation Effectiveness | 0.195 | 0.237 | 0.245 | 0.226 | 0.027 | 11.976 | 0.226 | Moderate | Tier 1 |
| C2 | Multiple Payment Mechanisms | 0.130 | 0.126 | 0.140 | 0.132 | 0.007 | 5.450 | 0.133 | High | Tier 2 |
| C3 | Platform Usability | 0.112 | 0.117 | 0.157 | 0.129 | 0.025 | 19.203 | 0.128 | Moderate | Tier 3 |
| C4 | Transaction Security and Trust | 0.397 | 0.335 | 0.302 | 0.345 | 0.048 | 13.996 | 0.345 | Moderate | Tier 1 |
| C5 | Operational Management Efficiency | 0.092 | 0.118 | 0.087 | 0.099 | 0.017 | 16.935 | 0.099 | Moderate | Tier 3 |
| C6 | Customer Service Support | 0.074 | 0.067 | 0.069 | 0.070 | 0.004 | 5.391 | 0.070 | High | Tier 3 |

## Table 4 - Spearman between expert groups
| groups | rho | ci95_low | ci95_high | strong_consensus |
|---|---|---|---|---|
| A vs B | 0.886 | 0.264 | 0.987 | False |
| A vs C | 0.657 | -0.331 | 0.958 | False |
| B vs C | 0.714 | -0.231 | 0.966 | False |

## Table 5 - aggregated Level 1 BWM (best = C4 by 58%, worst = C6 by 69%, xi* = 0.039)
| code | dimension | best_to_others | others_to_worst | final_weight | rank | tier |
|---|---|---|---|---|---|---|
| C4 | Transaction Security and Trust | 1 | 8 | 0.345 | 1 | Tier 1 |
| C1 | AI Recommendation Effectiveness | 3 | 4 | 0.226 | 2 | Tier 1 |
| C2 | Multiple Payment Mechanisms | 3 | 3 | 0.133 | 3 | Tier 2 |
| C3 | Platform Usability | 4 | 3 | 0.128 | 4 | Tier 3 |
| C5 | Operational Management Efficiency | 5 | 2 | 0.099 | 5 | Tier 3 |
| C6 | Customer Service Support | 8 | 1 | 0.070 | 6 | Tier 3 |

## Consistency by comparison task (Figure 5)
| task | n | mean_xi | sd_xi | max_xi | pct_below_threshold |
|---|---|---|---|---|---|
| L1 | 36 | 0.028 | 0.018 | 0.089 | 100.000 |
| C1 | 36 | 0.041 | 0.034 | 0.098 | 100.000 |
| C2 | 36 | 0.025 | 0.021 | 0.099 | 100.000 |
| C3 | 36 | 0.024 | 0.025 | 0.098 | 100.000 |
| C4 | 36 | 0.022 | 0.017 | 0.098 | 100.000 |
| C5 | 36 | 0.028 | 0.027 | 0.083 | 100.000 |
| C6 | 36 | 0.023 | 0.023 | 0.098 | 100.000 |

## Table 7 - global ranking of the 30 sub-criteria
| rank | code | sub_criterion | dimension | local_weight | dim_weight | global_weight | cumulative_pct | tier |
|---|---|---|---|---|---|---|---|---|
| 1 | C4-1 | Personal Data Protection | Transaction Security and Trust | 0.4728 | 0.3445 | 0.1629 | 16.2897 | I |
| 2 | C1-4 | Conversion Contribution | AI Recommendation Effectiveness | 0.4626 | 0.2260 | 0.1046 | 26.7466 | I |
| 3 | C4-4 | Dispute Resolution Assurance | Transaction Security and Trust | 0.2035 | 0.3445 | 0.0701 | 33.7581 | I |
| 4 | C3-3 | Shopping Flow Smoothness | Platform Usability | 0.4777 | 0.1279 | 0.0611 | 39.8664 | I |
| 5 | C2-3 | Payment Security | Multiple Payment Mechanisms | 0.4561 | 0.1328 | 0.0606 | 45.9244 | I |
| 6 | C4-2 | Transaction Transparency | Transaction Security and Trust | 0.1521 | 0.3445 | 0.0524 | 51.1644 | II |
| 7 | C1-1 | Recommendation Accuracy | AI Recommendation Effectiveness | 0.2161 | 0.2260 | 0.0489 | 56.0496 | II |
| 8 | C4-3 | Merchant Information Credibility | Transaction Security and Trust | 0.1057 | 0.3445 | 0.0364 | 59.6912 | II |
| 9 | C1-2 | Personalization Depth | AI Recommendation Effectiveness | 0.1605 | 0.2260 | 0.0363 | 63.3198 | II |
| 10 | C5-4 | System Stability | Operational Management Efficiency | 0.3675 | 0.0985 | 0.0362 | 66.9408 | II |
| 11 | C6-2 | Problem Resolution Capability | Customer Service Support | 0.4726 | 0.0702 | 0.0332 | 70.2578 | III |
| 12 | C2-4 | Financial System Stability | Multiple Payment Mechanisms | 0.2088 | 0.1328 | 0.0277 | 73.0310 | III |
| 13 | C1-3 | Real-Time Responsiveness | AI Recommendation Effectiveness | 0.1077 | 0.2260 | 0.0244 | 75.4664 | IV |
| 14 | C4-5 | Platform Reputation Mechanism | Transaction Security and Trust | 0.0659 | 0.3445 | 0.0227 | 77.7371 | IV |
| 15 | C2-2 | Payment Convenience | Multiple Payment Mechanisms | 0.1680 | 0.1328 | 0.0223 | 79.9688 | IV |
| 16 | C5-1 | Order Processing Efficiency | Operational Management Efficiency | 0.2181 | 0.0985 | 0.0215 | 82.1172 | IV |
| 17 | C3-1 | Interface Ease of Use | Platform Usability | 0.1606 | 0.1279 | 0.0205 | 84.1713 | IV |
| 18 | C5-5 | Overall Operational Efficiency | Operational Management Efficiency | 0.2005 | 0.0985 | 0.0198 | 86.1467 | IV |
| 19 | C3-2 | Navigation Clarity | Platform Usability | 0.1393 | 0.1279 | 0.0178 | 87.9286 | IV |
| 20 | C3-5 | Product Search Efficiency | Platform Usability | 0.1314 | 0.1279 | 0.0168 | 89.6089 | IV |
| 21 | C2-1 | Payment Diversity | Multiple Payment Mechanisms | 0.1161 | 0.1328 | 0.0154 | 91.1504 | IV |
| 22 | C5-2 | Inventory Management Support | Operational Management Efficiency | 0.1542 | 0.0985 | 0.0152 | 92.6692 | IV |
| 23 | C6-1 | Response Speed | Customer Service Support | 0.1734 | 0.0702 | 0.0122 | 93.8862 | IV |
| 24 | C1-5 | Content Diversity | AI Recommendation Effectiveness | 0.0530 | 0.2260 | 0.0120 | 95.0839 | IV |
| 25 | C3-4 | Mobile Device Compatibility | Platform Usability | 0.0910 | 0.1279 | 0.0116 | 96.2474 | IV |
| 26 | C6-5 | Customer Satisfaction Management | Customer Service Support | 0.1559 | 0.0702 | 0.0109 | 97.3417 | IV |
| 27 | C6-3 | After-Sales Service Completeness | Customer Service Support | 0.1435 | 0.0702 | 0.0101 | 98.3486 | IV |
| 28 | C2-5 | Cross-Platform Payment Support | Multiple Payment Mechanisms | 0.0511 | 0.1328 | 0.0068 | 99.0274 | IV |
| 29 | C5-3 | Data Analytics Support | Operational Management Efficiency | 0.0598 | 0.0985 | 0.0059 | 99.6164 | IV |
| 30 | C6-4 | Multi-Channel Support | Customer Service Support | 0.0547 | 0.0702 | 0.0038 | 100.0000 | IV |

## Table 8 - sensitivity (top-10)
| base_rank | code | baseline_G | min_rank | max_rank | max_shift | stability | critical_perturbation |
|---|---|---|---|---|---|---|---|
| 1 | C4-1 | 0.1629 | 1 | 1 | 0 | Very High | C1 weight -20% |
| 2 | C1-4 | 0.1046 | 2 | 2 | 0 | Very High | C1 weight -20% |
| 3 | C4-4 | 0.0701 | 3 | 5 | 2 | High | C4 weight -20% |
| 4 | C3-3 | 0.0611 | 3 | 7 | 3 | Moderate | C3 weight -20% |
| 5 | C2-3 | 0.0606 | 3 | 7 | 2 | High | C2 weight -20% |
| 6 | C4-2 | 0.0524 | 4 | 7 | 2 | High | C4 weight +20% |
| 7 | C1-1 | 0.0489 | 4 | 7 | 3 | Moderate | C1 weight +20% |
| 8 | C4-3 | 0.0364 | 8 | 12 | 4 | Moderate | C4 weight -20% |
| 9 | C1-2 | 0.0363 | 8 | 12 | 3 | Moderate | C1 weight -20% |
| 10 | C5-4 | 0.0362 | 8 | 11 | 2 | High | C5 weight +10% |
