# -*- coding: utf-8 -*-
"""Genere le rapport PDF (5 pages) des ajouts de la Tache 4."""
import json
import tempfile
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parent
# Renseigne par build() : nombre total de pages, ecrit dans le pied de page.
TOTAL_PAGES = [5]
# Les tableaux, ablations et figures sont relus dans les sorties reelles du depot.
VERIFY = ROOT
OUTPUT = Path(r"C:\Users\fafaf\Movies_Dataops_Project\reports\Tache4_Ajouts_Modeles_Multimodaux.pdf")

NAVY = colors.HexColor("#1f3a5f")
ACCENT = colors.HexColor("#2f6f8f")
LIGHT = colors.HexColor("#eef3f7")
GREY = colors.HexColor("#5b6770")
RULE = colors.HexColor("#c9d4de")

styles = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=styles["BodyText"], fontName="Helvetica", fontSize=8.6,
                      leading=11.4, alignment=TA_LEFT, spaceAfter=3.4, textColor=colors.HexColor("#1c1c1c"))
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.5, leading=9.5, spaceAfter=1.8)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.2, leading=9.0, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold", textColor=NAVY)
CELLNUM = ParagraphStyle("cellnum", parent=CELL, alignment=2)
CELLNUMB = ParagraphStyle("cellnumb", parent=CELLNUM, fontName="Helvetica-Bold", textColor=NAVY)
HEAD = ParagraphStyle("head", parent=BODY, fontName="Helvetica-Bold", fontSize=13.5, leading=16,
                      textColor=NAVY, spaceBefore=3, spaceAfter=4)
SUBHEAD = ParagraphStyle("subhead", parent=BODY, fontName="Helvetica-Bold", fontSize=9.6, leading=12,
                         textColor=ACCENT, spaceBefore=4.5, spaceAfter=2.4)
TITLE = ParagraphStyle("title", parent=BODY, fontName="Helvetica-Bold", fontSize=18.5, leading=22,
                       textColor=NAVY, spaceAfter=3)
KICKER = ParagraphStyle("kicker", parent=BODY, fontName="Helvetica-Bold", fontSize=8.2, leading=10,
                        textColor=ACCENT, spaceAfter=2)
NOTE = ParagraphStyle("note", parent=BODY, fontSize=7.6, leading=9.6, textColor=GREY)
CAPTION = ParagraphStyle("caption", parent=BODY, fontSize=7.2, leading=9, textColor=GREY, spaceBefore=1.5)


def bullet(text):
    return Paragraph(f'<font color="#2f6f8f">&#8226;</font>&nbsp;&nbsp;{text}', SMALL)


def table(rows, widths, header=True, zebra=True, align_right=(), font=7.2):
    data = []
    for index, row in enumerate(rows):
        line = []
        for position, value in enumerate(row):
            if header and index == 0:
                style = CELLNUMB if position in align_right else CELLB
            else:
                style = CELLNUM if position in align_right else CELL
            style = ParagraphStyle(f"s{font}{index}{position}", parent=style, fontSize=font)
            line.append(value if isinstance(value, Paragraph) else Paragraph(str(value), style))
        data.append(line)
    result = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, NAVY),
    ]
    if header:
        commands += [("BACKGROUND", (0, 0), (-1, 0), LIGHT),
                     ("LINEBELOW", (0, 0), (-1, 0), 0.8, NAVY)]
    if zebra:
        for index in range(1 if header else 0, len(data)):
            if index % 2 == 0:
                commands.append(("BACKGROUND", (0, index), (-1, index), colors.HexColor("#fafbfc")))
    result.setStyle(TableStyle(commands))
    return result


def code_block(lines, width):
    rows = [[Paragraph(f"<font face='Courier' size=7.2>{line}</font>", CELL)] for line in lines]
    block = Table(rows, colWidths=[width], hAlign="LEFT")
    block.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f4f7fa")),
        ("LINEBEFORE", (0, 0), (0, -1), 2.2, ACCENT),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
    ]))
    return block


def compose():
    """Construit la liste des elements du rapport ; appele deux fois."""
    story = []
    width = A4[0] - 36 * mm

    # ------------------------------ Page 1 ------------------------------
    story.append(Paragraph("UNIVERSITÉ SESAME &nbsp;&nbsp;·&nbsp;&nbsp; MODULE DEEP LEARNING "
                           "&nbsp;&nbsp;·&nbsp;&nbsp; A.U. 2026-2027", KICKER))
    story.append(Paragraph("Tâche 4 — Ce qui a été ajouté au dépôt", TITLE))
    story.append(Paragraph(
        "Pipeline multimodal <i>Movies_Dataops_Project</i>. Ce document décrit uniquement les ajouts de la "
        "Tâche 4 ; aucun fichier du pipeline de la Tâche 3 n'a été réécrit.", NOTE))
    story.append(Spacer(1, 5))

    story.append(Paragraph("Objectif et commande unique", SUBHEAD))
    story.append(Paragraph(
        "La Tâche 3 produisait des données préparées et le schéma de fusion. La Tâche 4 ajoute la chaîne "
        "d'apprentissage : un <b>Dataset</b> multimodal, un <b>collate</b> qui gère les modalités absentes, des "
        "<b>augmentations</b> propres aux affiches, quatre variantes de modèles (deux unimodales, une fusion "
        "tardive simple, la fusion par concaténation retenue), un <b>entraînement reproductible</b> sélectionné "
        "sur validation, un <b>suivi MLflow</b> complet et une <b>évaluation</b> comparative.", BODY))

    story.append(table(
        [["Commande", "Résultat"],
         ["<font face='Courier-Bold'>dvc repro ml/dvc.yaml</font>",
          "Rejoue le découpage, les embeddings, l'entraînement des 4 variantes × 3 graines et l'évaluation : "
          "tableau comparatif, ablations de modalité, figures, métriques MLflow."]],
        [58 * mm, width - 58 * mm], font=7.4))

    story.append(Paragraph("Où les fichiers ont été ajoutés", SUBHEAD))
    story.append(table(
        [["Emplacement", "Contenu ajouté"],
         ["<font face='Courier'>src/ml_config.py</font>",
          "Lecture et validation de la configuration, variantes, graines, empreintes de fichiers."],
         ["<font face='Courier'>src/ml_data.py</font>",
          "Index et découpage figé, <font face='Courier'>MultimodalDataset</font>, "
          "<font face='Courier'>collate</font>, augmentation, lecture des embeddings figés."],
         ["<font face='Courier'>src/models/</font>",
          "<font face='Courier'>encoders/</font> (ResNet-18, Transformer textuel, encodeur précalculé), "
          "<font face='Courier'>fusion/</font> (concaténation, tardive), <font face='Courier'>heads/</font> "
          "(multi-étiquettes), <font face='Courier'>multimodal.py</font> (assemblage)."],
         ["<font face='Courier'>src/dataset.py</font><br/><font face='Courier'>src/features.py</font>",
          "Étapes DVC : construction de l'index, puis calcul et versionnement des embeddings."],
         ["<font face='Courier'>src/train.py</font><br/><font face='Courier'>src/evaluate.py</font>",
          "Boucle d'entraînement, arrêt anticipé, métriques, ablation de modalité, tableaux et figures."],
         ["<font face='Courier'>src/ml_metrics.py</font><br/><font face='Courier'>src/ml_tracking.py</font>",
          "F1 macro, AP macro, AUC macro, choix du seuil ; enveloppe MLflow avec provenance."],
         ["<font face='Courier'>configs/model.yaml</font><br/><font face='Courier'>ml/dvc.yaml</font>",
          "Architecture déclarative (encodeurs, fusion, dropout de modalité) et pipeline de la Tâche 4."],
         ["<font face='Courier'>tests/test_models.py</font><br/><font face='Courier'>tests/demo_training.py</font>",
          "19 tests du modèle et entraînement de fumée CPU pour l'intégration continue."]],
        [50 * mm, width - 50 * mm], font=7.4))

    story.append(Paragraph("Fichiers existants : des ajouts en fin de fichier", SUBHEAD))
    story.append(Paragraph(
        "Quatre fichiers ont reçu un ajout final, sans modification des lignes existantes : "
        "<font face='Courier'>configs/params.yaml</font> (sections <font face='Courier'>dataset</font>, "
        "<font face='Courier'>train</font>, <font face='Courier'>features</font>, "
        "<font face='Courier'>evaluate</font>), <font face='Courier'>requirements.txt</font>, "
        "<font face='Courier'>.gitignore</font> (sorties locales) et "
        "<font face='Courier'>.github/workflows/ci.yml</font> (job <font face='Courier'>modeles</font>). "
        "Le <font face='Courier'>README.md</font> reçoit une section Tâche 4. "
        "<font face='Courier'>dvc.yaml</font> reste intact : la "
        "Tâche 4 vit dans son propre fichier <font face='Courier'>ml/dvc.yaml</font>.", BODY))
    story.append(code_block([
        "git status  #   nouveaux : src/ml_*.py, src/models/, ml/dvc.yaml, configs/model.yaml",
        "            #   ajouts   : 4 lignes de .gitignore, 5 dependances, 41 parametres YAML",
    ], width))

    story.append(Paragraph("Cette révision : des résultats réels", SUBHEAD))
    story.append(Paragraph(
        "Le pipeline a été réexécuté sur les données réelles du dépôt : 45 332 films valides, 8 188 affiches "
        "appariées, 8 048 films indexés et 12 exécutions d'entraînement. La fusion par concaténation passe "
        "devant le meilleur unimodal, F1 macro 0,4684 contre 0,4474. Les pages 4 et 5 remplacent les chiffres du "
        "jeu synthétique et récapitulent les fichiers modifiés. Le générateur du rapport, "
        "<font face='Courier'>build_task4_report.py</font>, est désormais versionné dans le dépôt.", BODY))

    # ------------------------------ Page 2 ------------------------------
    story.append(PageBreak())
    story.append(Paragraph("Partie A — Chargement des données", HEAD))
    story.append(Paragraph(
        "<b>Découpage.</b> <font face='Courier'>src/dataset.py</font> lit "
        "<font face='Courier'>data/processed/movies_multimodal.csv</font> et ne retient que les films dont "
        "l'affiche a été rattachée en Tâche 3. Le tirage 70/15/15 est effectué <b>une seule fois</b>, par "
        "identifiant de film, puis figé dans <font face='Courier'>index.csv</font> et "
        "<font face='Courier'>splits.json</font>. L'entraînement relit ce fichier : aucun nouveau découpage, donc "
        "aucune fuite entre ensembles. Un film reste dans un seul ensemble, avec toutes ses lignes.", BODY))
    story.append(Paragraph(
        "<b>Dataset.</b> <font face='Courier'>MultimodalDataset.__getitem__</font> renvoie "
        "<font face='Courier'>{'inputs': {...}, 'mask': {...}, 'y': ..., 'movie_id': ...}</font>. Le masque vaut "
        "<font face='Courier'>False</font> si le résumé est vide ou l'affiche illisible : la modalité est alors "
        "transmise à <font face='Courier'>None</font>, sans faire échouer le lot.", BODY))
    story.append(Paragraph(
        "<b>Collate.</b> <font face='Courier'>collate</font> empile les affiches en "
        "<font face='Courier'>(B, 3, 224, 224)</font>, complète les textes à la longueur maximale du lot "
        "(<font face='Courier'>input_ids</font> et <font face='Courier'>attention_mask</font>) et construit un "
        "masque booléen par modalité. Si une modalité est absente pour tout le lot, un tenseur nul est produit "
        "et la passe avant reste définie.", BODY))
    story.append(Paragraph(
        "<b>Augmentations.</b> Seul l'ensemble d'entraînement reçoit un miroir horizontal aléatoire des affiches "
        "(probabilité 0,5). Le choix est volontaire : un recadrage ou une rotation rendrait le résumé ou "
        "l'étiquette fausse. Le miroir conserve l'affiche entière, donc la cohérence entre modalités. "
        "L'augmentation est coupée sur validation et test, et ignorée sur les embeddings figés.", BODY))
    story.append(Paragraph(
        "<b>Cache de représentations.</b> L'étape <font face='Courier'>features</font> exécute une fois les "
        "encodeurs figés et écrit <font face='Courier'>data/features/{train,validation,test}.npz</font> en "
        "float16, versionnés par DVC. L'entraînement consomme ensuite ces vecteurs : la passe avant ne coûte plus "
        "qu'une projection, et le temps par époque tombe sous la seconde sur ce jeu.", BODY))

    story.append(Paragraph("Partie B et C — Modèles et fusion", HEAD))
    story.append(Paragraph(
        "Un seul modèle assemble encodeurs, fusion et tête à partir de "
        "<font face='Courier'>configs/model.yaml</font> ; les variantes sont des surcharges de configuration, pas "
        "des classes distinctes. Avec les encodeurs figés, chaque modalité <i>m</i> entre sous la forme "
        "<i>x</i>[<i>m</i>] dans R^256, et un jeton appris <i>t</i>[<i>m</i>] remplace la modalité absente. "
        "La représentation transmise à la fusion s'écrit : "
        "<i>M</i>[<i>m</i>] &middot; <i>x</i>[<i>m</i>] + (1 - <i>M</i>[<i>m</i>]) "
        "&middot; <i>t</i>[<i>m</i>], où <i>M</i>[<i>m</i>] est le masque de présence.", BODY))
    story.append(Paragraph(
        "<b>Fusion retenue (concaténation, Tâche 3).</b> Les deux représentations sont réunies puis projetées, "
        "avec une porte qui pondère leur contribution :", BODY))
    story.append(code_block([
        "z = proj([x^aff ; x^txt]) * sigmoid(Wg [x^aff ; x^txt] + bg)",
        "y_hat = sigmoid(Wc * GELU(Wh z + bh))          # 256 -> 256 -> nombre de genres",
    ], width))
    story.append(Paragraph(
        "<b>Fusion tardive (simple).</b> Chaque modalité produit sa propre prédiction, puis les prédictions sont "
        "moyennées avec le masque pour poids : seule une modalité présente contribue, et une modalité "
        "manquante est simplement ignorée dans la moyenne.", BODY))
    story.append(Paragraph(
        "<b>Perte.</b> Un film peut avoir plusieurs genres : la cible est binaire par genre et la perte est une "
        "BCE pondérée, avec un poids (N - n<sub>c</sub>)/n<sub>c</sub> par genre pour compenser le déséquilibre "
        "entre genres. Le seuil de décision est choisi sur la validation, de 0,10 à 0,90 par pas de 0,05.", BODY))
    story.append(table(
        [["Variante", "Modalités", "Fusion", "Sortie", "Paramètres"],
         ["unimodal-image", "affiche", "—", "logits (nb genres)", "269 074"],
         ["unimodal-texte", "résumé", "—", "logits (nb genres)", "269 074"],
         ["fusion-simple", "affiche + résumé", "tardive (moyenne)", "logits (nb genres)", "344 886"],
         ["fusion-retenue", "affiche + résumé", "concaténation + porte", "logits (nb genres)", "466 706"]],
        [34 * mm, 32 * mm, 38 * mm, 34 * mm, width - 138 * mm], align_right=(4,), font=7.2))
    story.append(Paragraph(
        "<b>Modalités manquantes.</b> Le masque sert à trois endroits : jeton appris dans la concaténation, "
        "moyenne pondérée dans la fusion tardive, et <i>modality dropout</i> (p = 0,2) à l'entraînement seulement. "
        "Une entrée entièrement absente produit une représentation nulle, jamais une exception.", BODY))

    # ------------------------------ Page 3 ------------------------------
    story.append(PageBreak())
    story.append(Paragraph("Partie D — Pipeline, entraînement et suivi", HEAD))
    story.append(table(
        [["Étape", "Entrées", "Sorties versionnées par DVC"],
         ["<b>ml_dataset</b>", "movies_multimodal.csv, params", "data/processed/ml/ (index, splits, résumé)"],
         ["<b>features</b>", "index, affiches, résumés, model.yaml", "data/features/ (embeddings, résumé)"],
         ["<b>train</b>", "features, index, configurations", "models/ (points de contrôle), reports/runs/"],
         ["<b>evaluate</b>", "models/, runs/, features/", "reports/metrics.json, metrics.csv, "
                                                            "modality_ablation.json, plots/"]],
        [24 * mm, 58 * mm, width - 82 * mm], font=7.4))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "Les paramètres viennent de <font face='Courier'>configs/params.yaml</font> et "
        "<font face='Courier'>configs/model.yaml</font>. <font face='Courier'>reports/metrics.json</font> est "
        "déclaré comme métrique DVC avec <font face='Courier'>cache: false</font> : changer une graine ou une "
        "époque invalide proprement l'étape d'évaluation.", SMALL))

    story.append(Paragraph("D.2 Bonnes pratiques d'entraînement", SUBHEAD))
    story.append(bullet("<b>Graines</b> fixées pour Python, NumPy et PyTorch (+ CUDA), "
                        "<font face='Courier'>use_deterministic_algorithms</font> actif, générateur du DataLoader "
                        "initialisé par la graine de l'exécution."))
    story.append(bullet("<b>Sélection sur validation</b> uniquement : meilleur F1 macro, sauvegarde du point de "
                        "contrôle, arrêt anticipé après 2 époques sans amélioration."))
    story.append(bullet("<b>Optimisation</b> : AdamW à taux différenciés (encodeurs 5e-5, fusion 1e-3), "
                        "<font face='Courier'>ReduceLROnPlateau</font>, écrêtage de gradient à 1,0, précision "
                        "mixte si un GPU est disponible."))
    story.append(bullet("<b>Journaux structurés</b> par époque : perte d'entraînement, F1 et AP de validation, "
                        "durée, mémoire de pointe (<font face='Courier'>tracemalloc</font>) et taux d'apprentissage."))

    story.append(Paragraph("D.3 Suivi d'expériences (MLflow)", SUBHEAD))
    story.append(table(
        [["Élément", "Contenu enregistré"],
         ["Paramètres", "Configuration complète aplatie : encodeurs, fusion, dimensions, dropout de modalité, "
                        "taux d'apprentissage par groupe, batch, époques, graine, fractions de découpage."],
         ["Traçabilité", "Commit Git (<font face='Courier'>git rev-parse HEAD</font>), empreinte SHA-256 de "
                         "<font face='Courier'>dvc.lock</font>, SHA-256 de <font face='Courier'>index.csv</font>, "
                         "version de Python."],
         ["Métriques", "Courbes train et validation par époque, puis métriques de test : F1 macro et micro, "
                       "AP macro, AUC macro, Hamming, nombre de paramètres."],
         ["Artefacts", "Meilleur point de contrôle, résumé JSON de l'exécution, tableau comparatif, provenance "
                       "et figures de l'évaluation."],
         ["Tags", "<font face='Courier'>unimodal-image</font>, <font face='Courier'>unimodal-texte</font>, "
                  "<font face='Courier'>fusion-simple</font>, <font face='Courier'>fusion-retenue</font>, "
                  "auteur, tâche."]],
        [28 * mm, width - 28 * mm], font=7.4))
    story.append(Spacer(1, 2))
    story.append(Paragraph(
        "Consultation : <font face='Courier'>mlflow ui --backend-store-uri .\\mlruns</font>. Le magasin reste "
        "local au dépôt, donc la démonstration ne dépend d'aucun serveur. Une exécution d'évaluation distincte "
        "enregistre le tableau comparatif et les figures.", SMALL))
    story.append(code_block([
        "run_name            tags.model_type      metrics.test_f1_macro",
        "image-seed42/43/44  unimodal-image       0.2725",
        "text-seed42/43/44   unimodal-texte       0.4474",
        "late-seed42/43/44   fusion-simple        0.4597",
        "concat-seed42/43/44 fusion-retenue       0.4684",
        "evaluate-seed42     evaluation           tableau + figures",
    ], width))

    story.append(Paragraph("D.4 Intégration continue", SUBHEAD))
    story.append(Paragraph(
        "Le job <font face='Courier'>modeles</font> de <font face='Courier'>.github/workflows/ci.yml</font> "
        "installe PyTorch CPU, vérifie le code avec Ruff, exécute "
        "<font face='Courier'>tests/test_models.py</font>, puis "
        "<font face='Courier'>tests/demo_training.py</font> (une époque, deux lots, embeddings synthétiques, CPU). "
        "Le job <font face='Courier'>qualite</font> de la Tâche 3 est conservé. Les tests du modèle sont ignorés "
        "proprement si PyTorch est absent, ce qui laisse la suite de la Tâche 3 exécutable seule.", BODY))

    story.append(Paragraph("C.3 Tests unitaires ajoutés", SUBHEAD))
    story.append(table(
        [["Test", "Ce qu'il vérifie"],
         ["Dimensions", "Forme (B, nb genres) sur un lot réellement produit par le DataLoader."],
         ["Modalité manquante", "Passe avant correcte avec le texte absent, puis avec les deux modalités absentes."],
         ["Sur-apprentissage", "Perte divisée par plus de deux sur un lot fixe, en 40 itérations."],
         ["Reproductibilité", "Deux entraînements à graine égale donnent les mêmes métriques et le même seuil."],
         ["Fusion tardive", "La moyenne pondérée change lorsqu'une modalité est masquée."],
         ["Métriques et découpage", "AP macro et F1 macro comparés à des valeurs calculées à la main ; "
                                    "ensembles train, validation et test sans recouvrement."]],
        [36 * mm, width - 36 * mm], font=7.4))

    # ------------------------------ Page 4 ------------------------------
    story.append(PageBreak())
    story.append(Paragraph("Partie E — Résultats sur les données réelles", HEAD))
    story.append(Paragraph(
        "Cette édition remplace les chiffres du jeu synthétique par une exécution complète sur les données "
        "réelles du dépôt. Les fichiers <font face='Courier'>movies_metadata.csv</font> (45 466 lignes), "
        "<font face='Courier'>ratings_small.csv</font> (100 004 notes) et les 8 252 affiches ont été restaurés "
        "depuis l'historique Git, puis <font face='Courier'>dvc repro</font> a produit 45 332 films valides. "
        "L'alignement rattache 8 188 films à une affiche et l'index d'apprentissage retient 8 048 films sur "
        "18 genres, découpés 5 634 / 1 207 / 1 207. Les embeddings ResNet-18 et all-MiniLM-L6-v2 "
        "(256 dimensions) sont calculés une fois par l'étape <font face='Courier'>features</font>, puis les "
        "quatre variantes sont entraînées sur les graines 42, 43 et 44, soit 12 exécutions MLflow, sur CPU avec "
        "PyTorch 2.9.0+cpu.", BODY))

    table_metrics = json.loads((VERIFY / "reports/metrics.json").read_text(encoding="utf-8"))
    rows = [["Modèle", "Modalités", "F1 macro (moy. ± é.-t.)", "AP macro", "AUC macro", "Paramètres", "s/ép."]]
    for row in table_metrics["rows"]:
        rows.append([
            row["model"], row["modalities"],
            f"{row['metric_main_mean']:.4f} ± {row['metric_main_std']:.4f}",
            f"{row['metric_secondary_mean']:.4f}",
            f"{row['roc_auc_macro']:.4f}",
            f"{row['parameters']:,}".replace(",", " "),
            f"{row['epoch_seconds']:.2f}",
        ])
    story.append(table(rows, [47 * mm, 19 * mm, 36 * mm, 19 * mm, 20 * mm, 22 * mm, width - 163 * mm],
                       align_right=(2, 3, 4, 5, 6), font=7.4))
    story.append(Paragraph(
        "Métrique principale, le F1 macro, moyenné sur trois graines et sur les 18 genres après choix du seuil "
        "sur validation. L'AP macro est la métrique secondaire, insensible au seuil. Les 8 048 films se "
        "répartissent en 5 634 / 1 207 / 1 207 et le test ne sert qu'une fois, après sélection du point de "
        "contrôle sur la validation.", CAPTION))

    story.append(Paragraph("Lecture des résultats", SUBHEAD))
    story.append(Paragraph(
        "<b>La fusion apporte-t-elle un gain ?</b> Oui. La concaténation atteint 0,4684 de F1 macro contre "
        "0,4474 pour le meilleur unimodal, le résumé, soit +0,021. Ce gain dépasse nettement la dispersion des "
        "graines, 0,0027 pour la concaténation contre 0,0076 pour le texte seul. L'AP macro progresse de 0,4798 "
        "à 0,5059 et l'AUC de 0,8396 à 0,8509. L'affiche seule reste faible, 0,2725 de F1 et 0,6871 d'AUC, car "
        "l'encodeur ResNet-18 est figé et six époques suffisent à peine à apprendre la projection ; la fusion "
        "exploite surtout le résumé et ajoute une information visuelle modeste mais régulière.", BODY))
    story.append(Paragraph(
        "<b>Fusion retenue contre fusion simple ?</b> Les deux mesures ne désignent pas le même gagnant. La "
        "concaténation mène sur le F1 macro, 0,4684 contre 0,4597, alors que la fusion tardive mène sur le "
        "classement, AP macro 0,5212 contre 0,5059 et AUC 0,8603 contre 0,8509, avec 344 886 paramètres contre "
        "466 706. Les écarts restent du même ordre et les deux exécutions demeurent donc comparées. La "
        "concaténation garde l'avantage au seuil retenu, la fusion tardive obtient de meilleures probabilités. "
        "Le choix de la Tâche 5 devra expliciter laquelle des deux propriétés compte.", BODY))

    curves = VERIFY / "reports/plots/learning_curves.png"
    if curves.exists():
        story.append(Image(str(curves), width=width * 0.93, height=width * 0.93 * 0.38))
        story.append(Paragraph("Courbes d'apprentissage, perte d'entraînement et F1 macro de validation, moyenne "
                               "des trois graines par variante. La courbe de l'affiche seule s'arrête à l'époque 4 "
                               "par arrêt anticipé ; les trois autres montent encore à l'époque 6.", CAPTION))

    confusion = VERIFY / "reports/plots/confusion_matrices.png"
    if confusion.exists():
        story.append(Image(str(confusion), width=width, height=width * 0.36))
        story.append(Paragraph("Matrices de confusion par genre pour la fusion retenue, graine 42, au seuil "
                               "choisi sur la validation. Les faux négatifs dominent sur les genres rares.", CAPTION))

    # ------------------------------ Page 5 ------------------------------
    story.append(PageBreak())
    comparison = VERIFY / "reports/plots/model_comparison.png"
    if comparison.exists():
        story.append(Image(str(comparison), width=width * 0.46, height=width * 0.46 * 0.54))
        story.append(Paragraph("F1 macro de test par variante, avec l'écart-type sur trois graines. L'affiche "
                               "seule se détache nettement en dessous des trois autres variantes.", CAPTION))

    story.append(Paragraph("Que se passe-t-il quand on masque une modalité ?", SUBHEAD))
    ablation = json.loads((VERIFY / "reports/modality_ablation.json").read_text(encoding="utf-8"))
    rows = [["Exécution", "Les deux modalités", "Sans affiche", "Sans résumé"]]
    for key, value in ablation.items():
        rows.append([key, f"{value['both']:.4f}", f"{value['without_image']:.4f}", f"{value['without_text']:.4f}"])
    story.append(table(rows, [42 * mm, 36 * mm, 32 * mm, 32 * mm], align_right=(1, 2, 3), font=7.4))
    story.append(Paragraph(
        "Retirer l'affiche coûte entre 0,019 et 0,040 de F1 macro, alors que retirer le résumé fait tomber le "
        "score entre 0,21 et 0,27, soit une perte de 0,22 à 0,26. Le résumé domine donc largement. La fusion "
        "tardive conserve 0,43 quand l'affiche manque : sa moyenne pondérée se rabat sur la seule modalité "
        "présente.", CAPTION))

    story.append(Paragraph("Sur-apprentissage ou sous-apprentissage ?", SUBHEAD))
    story.append(Paragraph(
        "La perte d'entraînement descend de 1,00 à 0,69 pour la concaténation et le F1 de validation monte "
        "encore de 0,39 à 0,47 entre les époques 1 et 6. Seules les exécutions image des graines 42 et 43 s'arrêtent à "
        "l'époque 4 par arrêt anticipé ; les autres vont jusqu'à la sixième époque et progressent encore. La "
        "limite vient donc surtout des six époques configurées. La validation "
        "sert de critère de sélection et le test n'intervient qu'une fois, à la fin.", BODY))

    story.append(Paragraph("Limites de cette exécution", SUBHEAD))
    story.append(bullet("<b>Couverture des affiches.</b> 8 188 films sur 45 332 ont une affiche appariée. Les "
                        "résultats décrivent ce sous-ensemble, dont la distribution peut différer du catalogue "
                        "complet."))
    story.append(bullet("<b>Encodeurs figés.</b> L'entraînement consomme les embeddings de l'étape "
                        "<font face='Courier'>features</font>. Le dégel progressif de ResNet-18 et de MiniLM "
                        "reste à faire en Tâche 5."))
    story.append(bullet("<b>Six époques sur CPU.</b> Le cache d'embeddings ramène chaque époque sous six "
                        "secondes. Augmenter les époques est la première piste d'amélioration."))
    story.append(bullet("<b>Notes non utilisées.</b> Les 100 004 notes valides alimentent l'export DataOps, mais "
                        "l'index d'apprentissage ne les joint pas, faute de table de correspondance MovieLens et "
                        "TMDB."))

    story.append(Paragraph("Pistes pour la Tâche 5", SUBHEAD))
    story.append(Paragraph(
        "Recherche d'hyperparamètres (dimension de fusion, dropout de modalité, taux différenciés), ablations "
        "complètes (porte, jeton appris, perte pondérée), perte auxiliaire unimodale ou modulation de gradient "
        "pour corriger la domination du texte, dégel progressif des encodeurs, puis explicabilité (Grad-CAM sur "
        "l'affiche, attention sur les mots du résumé).", BODY))

    story.append(Paragraph("Modifications de cette révision", SUBHEAD))
    story.append(Paragraph(
        "Le rapport est désormais généré par un script du dépôt, et non plus depuis un dossier de travail "
        "externe. Les chiffres ci-dessus proviennent des sorties produites sur les données réelles.", BODY))
    story.append(table(
        [["Fichier", "Ce qui change"],
         ["<font face='Courier'>build_task4_report.py</font>",
          "Nouveau générateur du rapport. Il lit <font face='Courier'>reports/metrics.json</font>, "
          "<font face='Courier'>reports/modality_ablation.json</font> et les figures de "
          "<font face='Courier'>reports/plots/</font> à la racine du dépôt."],
         ["<font face='Courier'>reports/metrics.json</font><br/><font face='Courier'>metrics.csv</font><br/>"
          "<font face='Courier'>modality_ablation.json</font><br/><font face='Courier'>plots.json</font>",
          "Tableau, ablations et index des figures recalculés par "
          "<font face='Courier'>python -m src.evaluate</font> sur les 12 exécutions réelles."],
         ["<font face='Courier'>reports/plots/</font><br/><font face='Courier'>dvc.lock</font><br/>"
          "<font face='Courier'>data/raw.dvc</font>",
          "Figures régénérées et empreintes mises à jour par "
          "<font face='Courier'>dvc repro</font>. Les codes de "
          "<font face='Courier'>src/</font> et de la Tâche 3 restent inchangés."],
         ["<font face='Courier'>reports/Tache4_Ajouts_<br/>Modeles_Multimodaux.pdf</font>",
          "Cette édition, réécrite avec les résultats réels et une page de synthèse des modifications."]],
        [46 * mm, width - 46 * mm], font=7.2))

    story.append(Paragraph(
        "<b>Reproduire :</b> <font face='Courier'>dvc repro</font>, puis "
        "<font face='Courier'>dvc repro ml/dvc.yaml</font> rejouent la préparation et l'apprentissage. "
        "<font face='Courier'>python -m src.evaluate</font> recalcule les tableaux et figures, et "
        "<font face='Courier'>python build_task4_report.py</font> régénère ce PDF à partir de ces sorties.",
        CAPTION))
    return story


def footer(canvas, document):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.6)
    canvas.line(18 * mm, 13 * mm, A4[0] - 18 * mm, 13 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(GREY)
    canvas.drawString(18 * mm, 9 * mm, "Tâche 4 — ajouts au dépôt Movies_Dataops_Project")
    canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"Page {document.page} / {TOTAL_PAGES[0]}")
    canvas.restoreState()

def build():
    from pypdf import PdfReader

    page = dict(pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm,
                bottomMargin=17 * mm)
    with tempfile.TemporaryDirectory() as folder:
        draft_path = Path(folder) / "draft.pdf"
        SimpleDocTemplate(str(draft_path), **page).build(
            compose(), onFirstPage=footer, onLaterPages=footer)
        TOTAL_PAGES[0] = len(PdfReader(str(draft_path)).pages)
    document = SimpleDocTemplate(
        str(OUTPUT), **page, title="Tâche 4 — Ajouts au dépôt", author="Binôme SESAME",
        subject="Modèles multimodaux, pipeline et suivi d'expériences",
    )
    document.build(compose(), onFirstPage=footer, onLaterPages=footer)
    print("PDF", OUTPUT, OUTPUT.stat().st_size)


if __name__ == "__main__":
    build()
