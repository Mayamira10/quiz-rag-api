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

5 questions issues du corpus, 2 questions hors périmètre, 20 candidats vectoriels avant reranking.
Un passage est correct s'il appartient au bon chapitre et recouvre les pages de la source.

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR | Bon chapitre en top-1 | Chapitre résolu (vote top-6) |
|---|---|---|---|---|---|---|
| Recherche vectorielle seule | 80.0 % | 80.0 % | 80.0 % | 0.811 | 80.0 % | 80.0 % |
| Vectoriel + reranking | 100.0 % | 100.0 % | 100.0 % | 1.000 | 100.0 % | 80.0 % |

### Precision@k et Recall@k

| k | Precision vectoriel | Precision reranking | Recall vectoriel | Recall reranking |
|---|---|---|---|---|
| 1 | 80.0 % | 100.0 % | 80.0 % | 100.0 % |
| 3 | 26.7 % | 33.3 % | 80.0 % | 100.0 % |
| 5 | 16.0 % | 20.0 % | 80.0 % | 100.0 % |
| 6 | 13.3 % | 16.7 % | 80.0 % | 100.0 % |

Une question a souvent peu de passages pertinents : la precision@k baisse alors mécaniquement quand k augmente.

### Context precision (juge LLM, top-6, 5 questions)

- Recherche vectorielle seule : 78.3 %
- Vectoriel + reranking : 100.0 %

### Filtre « hors périmètre » (score du meilleur passage)

Score du reranker :

| Seuil | Questions du cours conservées | Hors-sujet rejetés | Exactitude équilibrée |
|---|---|---|---|
| -6.0 | 100.0 % | 0.0 % | 50.0 % |
| -5.0 | 100.0 % | 0.0 % | 50.0 % |
| -4.0 | 100.0 % | 0.0 % | 50.0 % |
| -3.0 | 100.0 % | 50.0 % | 75.0 % |
| -2.0 | 100.0 % | 50.0 % | 75.0 % |
| -1.0 | 100.0 % | 50.0 % | 75.0 % |
| 0.0 (actuel) | 80.0 % | 100.0 % | 90.0 % |
| 1.0 (recommandé) | 80.0 % | 100.0 % | 90.0 % |
| 2.0 | 80.0 % | 100.0 % | 90.0 % |
| 3.0 | 60.0 % | 100.0 % | 80.0 % |
| 4.0 | 60.0 % | 100.0 % | 80.0 % |

Distance vectorielle (repli sans reranker) :

| Seuil | Questions du cours conservées | Hors-sujet rejetés | Exactitude équilibrée |
|---|---|---|---|
| 0.10 | 0.0 % | 100.0 % | 50.0 % |
| 0.12 | 0.0 % | 100.0 % | 50.0 % |
| 0.14 | 20.0 % | 100.0 % | 60.0 % |
| 0.16 | 60.0 % | 100.0 % | 80.0 % |
| 0.17 (actuel) | 80.0 % | 100.0 % | 90.0 % |
| 0.18 (recommandé) | 100.0 % | 100.0 % | 100.0 % |
| 0.20 | 100.0 % | 0.0 % | 50.0 % |
| 0.22 | 100.0 % | 0.0 % | 50.0 % |
| 0.24 | 100.0 % | 0.0 % | 50.0 % |

## 2. Génération des QCM

Un second modèle (`openai/gpt-oss-20b`) répond à chaque QCM à partir du seul passage cité, sans connaître la bonne réponse.

| Mesure | Résultat |
|---|---|
| Chapitres testés | 1 |
| Chapitres avec le nombre de questions demandé | 1 / 1 |
| Questions générées | 3 |
| Temps moyen par chapitre | 3.2 s |
| Accord du solveur avec la bonne réponse | 100.0 % |
| Questions sans réponse possible depuis la source citée | 0.0 % |
| Format mobile respecté (question ≤ 140, propositions ≤ 60 caractères) | 100.0 % |
| Faithfulness (3 questions jugées) | 100.0 % |
| Answer relevancy | 100.0 % |

Répartition de la bonne réponse : {'B': 2, 'A': 1}
Répartition des niveaux : {'easy': 1, 'medium': 1, 'hard': 1}

## Limites

- Les questions de test sont générées à partir des passages : elles sont plus proches du texte que des questions réelles, les scores de récupération sont donc optimistes.
- Le solveur est un LLM : un désaccord peut venir de lui. Les désaccords listés sont à vérifier à la main.
- Échantillon réduit (quelques dizaines de questions) : les écarts de quelques points ne sont pas significatifs.
- Les requêtes très courtes (quelques mots) ne sont pas évaluées.
