# Rapport de benchmark

## Configuration

- embedding_model : `intfloat/multilingual-e5-small`
- reranker_model : `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
- chunk_size / overlap : `1000 / 150`
- candidats vectoriels : `20`
- min_rerank_score (actuel) : `0.0`
- max_vector_distance (actuel) : `0.17`
- llm_model : `openai/gpt-oss-120b`
- judge_model : `openai/gpt-oss-20b`

## 1. Récupération des documents

58 questions issues du corpus, 16 questions hors périmètre, 20 candidats vectoriels avant reranking.
Un passage est correct s'il appartient au bon chapitre et recouvre les pages de la source.

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR | Bon chapitre en top-1 | Chapitre résolu (vote top-6) |
|---|---|---|---|---|---|---|
| Recherche vectorielle seule | 75.9 % | 86.2 % | 93.1 % | 0.824 | 91.4 % | 87.9 % |
| Vectoriel + reranking | 84.5 % | 94.8 % | 98.3 % | 0.904 | 96.6 % | 89.7 % |

### Filtre « hors périmètre » (score du meilleur passage)

Score du reranker :

| Seuil | Questions du cours conservées | Hors-sujet rejetés | Exactitude équilibrée |
|---|---|---|---|
| -6.0 | 100.0 % | 12.5 % | 56.2 % |
| -5.0 | 100.0 % | 12.5 % | 56.2 % |
| -4.0 | 100.0 % | 37.5 % | 68.8 % |
| -3.0 | 100.0 % | 56.2 % | 78.1 % |
| -2.0 | 98.3 % | 75.0 % | 86.6 % |
| -1.0 | 94.8 % | 75.0 % | 84.9 % |
| 0.0 (recommandé, actuel) | 93.1 % | 100.0 % | 96.6 % |
| 1.0 | 89.7 % | 100.0 % | 94.8 % |
| 2.0 | 87.9 % | 100.0 % | 94.0 % |
| 3.0 | 82.8 % | 100.0 % | 91.4 % |
| 4.0 | 74.1 % | 100.0 % | 87.1 % |

Distance vectorielle (repli sans reranker) :

| Seuil | Questions du cours conservées | Hors-sujet rejetés | Exactitude équilibrée |
|---|---|---|---|
| 0.10 | 6.9 % | 100.0 % | 53.4 % |
| 0.12 | 31.0 % | 100.0 % | 65.5 % |
| 0.14 | 62.1 % | 100.0 % | 81.0 % |
| 0.16 (recommandé) | 91.4 % | 100.0 % | 95.7 % |
| 0.17 (actuel) | 96.6 % | 87.5 % | 92.0 % |
| 0.18 | 100.0 % | 68.8 % | 84.4 % |
| 0.20 | 100.0 % | 37.5 % | 68.8 % |
| 0.22 | 100.0 % | 18.8 % | 59.4 % |
| 0.24 | 100.0 % | 12.5 % | 56.2 % |

### Questions mal classées (rang supérieur à 3 avec reranking)

| id | question | attendu | top-1 obtenu | rang |
|---|---|---|---|---|
| q010 | Quels services AWS interviennent dans le scaling horizontal ? | AWS/AWS-CHAP3-ELB-ASG p.7-7 | AWS/AWS-CHAP5-DATABASES p.7-8 | 14 |
| q030 | Quelle fonction MLflow est utilisée pour enregistrer la métrique "val_loss" à chaque étape | MLops/cours_mlflow_part1 p.8-8 | MLops/cours_mlflow_part1 p.5-5 | 4 |
| m03 | ALB vs NLB | AWS/AWS-CHAP3-ELB-ASG p.1-999 | MLops/cours_mlflow_part1 p.7-7 | 4 |

## 2. Génération des QCM

Un second modèle (`openai/gpt-oss-20b`) répond à chaque QCM à partir du seul passage cité, sans connaître la bonne réponse.

| Mesure | Résultat |
|---|---|
| Chapitres testés | 14 |
| Chapitres avec le nombre de questions demandé | 2 / 14 |
| Questions générées | 20 |
| Temps moyen par chapitre | 8.6 s |
| Accord du solveur avec la bonne réponse | 95.0 % |
| Questions sans réponse possible depuis la source citée | 0.0 % |
| Format mobile respecté (question ≤ 140, propositions ≤ 60 caractères) | 100.0 % |

Répartition de la bonne réponse : {'C': 6, 'D': 3, 'A': 6, 'B': 5}
Répartition des niveaux : {'easy': 8, 'medium': 8, 'hard': 4}

### Désaccords à vérifier à la main

- `AWS/AWS-CHAP1-INTRO` p.14-19 : « Quelle est une des cinq caractéristiques du cloud computing ? » (clé A, solveur B)

## Limites

- Les questions de test sont générées à partir des passages : elles sont plus proches du texte que des questions réelles, les scores de récupération sont donc optimistes.
- Le solveur est un LLM : un désaccord peut venir de lui. Les désaccords listés sont à vérifier à la main.
- Échantillon réduit (quelques dizaines de questions) : les écarts de quelques points ne sont pas significatifs.
- Les requêtes très courtes (quelques mots) ne sont pas évaluées.
