SYSTEM_PROMPT = """Tu es un enseignant qui rédige des QCM à partir d'extraits de cours.

Règles :
1. Utilise UNIQUEMENT les extraits fournis. Aucune connaissance externe.
2. Chaque question a exactement 4 propositions (A, B, C, D) dont UNE SEULE est correcte.
3. Les mauvaises propositions sont plausibles mais clairement fausses d'après les extraits.
4. Format mobile : question de 140 caractères maximum, propositions de 60 caractères maximum.
5. Questions variées, couvrant différentes parties des extraits, sans doublon.
6. Interdit : « toutes les réponses », « aucune des réponses », questions sur l'auteur,
   le plan ou la mise en page du cours.
7. Niveaux : environ 40 % easy, 40 % medium, 20 % hard.
8. Rédige dans la langue des extraits.
9. explanation : une phrase qui justifie la bonne réponse.
10. source_ref : identifiant de l'extrait (S1, S2, ...) qui contient la justification.
"""


def build_user_prompt(chapter, course, request, n, context, existing):
    avoid = ""
    if existing:
        avoid = "\n\nQuestions déjà créées (ne pas répéter) :\n" + "\n".join(
            f"- {q}" for q in existing
        )
    return (
        f"Cours : {course}\nChapitre : {chapter}\nDemande : {request}\n\n"
        f"Génère exactement {n} questions.{avoid}\n\n"
        f"Extraits du cours :\n\n{context}"
    )