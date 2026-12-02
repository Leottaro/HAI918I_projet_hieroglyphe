#import "@preview/touying:0.7.4": *
#import themes.simple: *

#let presentation-info = (
  title: [Projet IMAGE — Hiéroglyphes],
  subtitle: [Oral 2 Déc 2026],
  author: [Léo HAFDANE · Mathys CHAMPENOIS · Yaqi ZHANG],
  institution: [Université de Montpellier],
)

// Une section par diapositive, avec détection des débordements.
#show: simple-theme.with(
  aspect-ratio: "16-9",
  header: presentation-info.title,
  header-right: presentation-info.subtitle,
  subslide-preamble: block(
    below: 0.65em,
    text(size: 28pt, weight: "bold", utils.display-current-heading(level: 2)),
  ),
  config-info(..presentation-info),
  config-page(margin: (left: 36pt, right: 36pt, top: 42pt, bottom: 32pt)),
  config-common(breakable: false, detect-overflow: true),
)

#set text(size: 20pt, lang: "fr")
#set par(leading: 0.45em, spacing: 0.65em)
#set list(tight: false, spacing: 0.45em)
#set enum(tight: false, spacing: 0.65em)
#set figure(gap: 0.3em)
#show figure.caption: set text(size: 12pt, fill: rgb("#555555"))

#title-slide[
  #text(size: 34pt, weight: "bold")[#presentation-info.title]

  #v(0.5em)
  #text(size: 25pt)[#presentation-info.subtitle]

  #v(1em)
  #text(size: 19pt)[#presentation-info.author]

  #text(size: 17pt)[#presentation-info.institution]
]

#let c-problem  = rgb("#b3261e")
#let c-solution = rgb("#1b7f3b")
#let c-todo     = rgb("#b26a00")

#let tag(color, body) = text(weight: "bold", fill: color, body)

#let card(title, img, problem, solution, todo: none) = block(
  width: 100%, breakable: false,
)[
  #text(size: 18pt, weight: "bold")[#title]
  #v(0.2em)
  #img
  #v(0.5em)
  #set text(size: 15pt)
  #set par(leading: 0.4em, spacing: 0.6em)

  #tag(c-problem)[Problème~:] #problem

  #tag(c-solution)[Solution~:] #solution

  #if todo != none [
    #tag(c-todo)[À faire~:] #todo
  ]
]

== L'état de l'art

#[
  #set text(size: 21pt)
  #set par(leading: 0.5em)
  #set list(tight: false, spacing: 0.8em)

  #v(0.8em)

  #cols()[
    #text(size: 23pt, weight: "bold")[Classification directe par CNN]

    - Glyphnet @barucci2021glyphnet.
      - #text(size: 18pt)[un modèle léger conçu pour classifier les hiéroglyphes]
    - ConvNeXt avec CVV @fuentesferrer2025cvv.
      - #text(size: 18pt)[Plusieurs modèles ConvNext entraîner sur différents découpages des données.]

    #figure(
      image(
        "images/end_to_end_CNN.png",
        width: 100%,
        fit: "contain"
      ),
      caption: [Classification par CNN : MobileNet @fuentesjimenez2025ocrptct.],
    )
  ][
    #text(size: 23pt, weight: "bold")[Classification par apprentissage métrique]

    - Apprendre un espace de représentation où les signes similaires sont proches.
    - Classifier par similarité avec les prototypes des classes.
    
    #figure(
      image(
        "images/apprentissage_métrique.png",
        width: 80%,
        fit: "contain"
      ),
      caption: [Classification par similarité @fuentesjimenez2025ocrptct.],
    )
  ]
]

== Glyphnet

#[
  #set text(size: 16pt)
  #set par(leading: 0.35em, spacing: 0.45em)
  #set list(tight: true, spacing: 0.35em)
  #show figure.caption: set text(size: 11pt, fill: rgb("#555555"))

  #grid(
    columns: (1fr, 1.35fr),
    column-gutter: 18pt,
    align: top,

    // Colonne gauche : infos clés du dataset + exemple
    [
      *Jeu de données public*
      - *4 210* images (niveaux de gris, $75 times 50$ px)
      - *171 classes* + `UNKNOWN` (172 étiquettes)
      - Fort déséquilibre : *1 à 448* images / classe
      - *Top 40 classes* retenues pour les premiers essais

      #v(6pt)
      #align(center)[
        #figure(
          image("images/exemple_image_glyphnet_01.png", height: 95pt, fit: "contain"),
          caption: [Exemple d'image du dataset.],
        )
      ]
    ],

    // Colonne droite : perte sans / avec augmentation
    [
      *Perte : sans vs avec augmentation*
      #v(4pt)
      #grid(
        columns: (1fr, 1fr),
        column-gutter: 10pt,
        stack(
          spacing: 4pt,
          align(center)[#text(size: 14pt, weight: "bold")[Sans augmentation]],
          image("images/glyphnet_trained_30_epochs_loss.png", width: 100%, height: 195pt, fit: "contain"),
        ),
        stack(
          spacing: 4pt,
          align(center)[#text(size: 14pt, weight: "bold")[Avec augmentation]],
          image("images/glyphnet_trained_128_epochs_loss-augmented.png", width: 100%, height: 195pt, fit: "contain"),
        ),
      )
      #v(2pt)
      #align(center)[#text(size: 11pt, fill: rgb("#555555"))[Comparaison de la loss (30 vs ~128 époques).]]
    ],
  )
]

== Le jeu de données

#grid(
  columns: (1.6fr, 1fr, 1fr),
  gutter: 12pt,
  align: horizon, 
  [
    - Les images ne font pas toutes la même taille/format
    - Certaines ont beaucoup d'imperfections
    - Elles sont très peu nombreuses
    - Beaucoup de caractéristiques à classifier
  ],

  stack(
    dir: ttb,
    spacing: 2pt,
    image("images/CK_140.png", width: 100%, height: 42%, fit: "contain"),
    image("images/TT_55_1.png", width: 150%, height: 42%, fit: "contain"),
  ),

  image("images/KIU_556_2.png", width: 100%, height: 86%, fit: "contain")
)

== Solutions sur le jeu de donnée

#grid(
  columns: (1fr, 1fr, 1fr),
  column-gutter: 18pt,

  card(
    [1 · Imagettes hétérogènes],
    grid(
      columns: (0.25fr, 0.25fr),
      column-gutter: 6pt,
      image("images/KIU_795.png", width: 100%),
      image("images/KIU_795_resize_pad.png", width: 100%)
    ),
    [Taille et format des imagettes différents.],
    [Resize + padding à 128x128],
  ),

  card(
    [2 · Signes difficiles],
    grid(
      columns: (0.25fr, 0.25fr),
      column-gutter: 6pt,
      image("images/Khonsou_portique_mur_sud_4.png", width: 100%),
      image("images/KIU_1207.png", width: 100%)
    ),
    [Signes abîmés, plusieurs signes par image, signe mélangé à d'autres.],
    [Prétraiter les images à la main où ne pas entrainer sur ces images.]
  ),

  card(
    [3 · Peu d'images],
    grid(
      columns: (0.25fr, 0.25fr),
      column-gutter: 6pt,
      image("images/KIU_795.png", width: 100%),
      image("images/KIU_795_resize_pad_flip_augment_all.png", width: 100%)
    ),
    [Signes abîmés, plusieurs signes par image, signe mélangé à d'autres.],
    [Prétraiter les images à la main où ne pas entrainer sur ces images.]
  )
)

== Résultats classification brute - 1
#stack(
  spacing: 16pt,
  grid(
    columns: (0.2fr, 0.2fr, 0.2fr),
    column-gutter: 16pt,
    stack(
      spacing: 1pt,
      image(
        "images/confusion_matrix_avg_f1_Combinaison.png",
        width: 80%,
        fit: "contain",
      ),
      [Combinaison],
    ),
    stack(
      spacing: 1pt,
      image(
        "images/confusion_matrix_avg_f1_Nombre_doigts.png",
        width: 80%,
        fit: "contain",
      ),
      [Nombre doigts],
    ),
    stack(
      spacing: 1pt,
      image(
        "images/confusion_matrix_avg_f1_Pavois.png",
        width: 80%,
        fit: "contain",
      ),
      [Pavois],
    ),
  ),
  grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 16pt,
    stack(
      spacing: 1pt,
      image(
        "images/confusion_matrix_avg_f1_Type_de_jointure.png",
        width: 80%,
        fit: "contain",
      ),
      [Type de jointure],
    ),
    stack(
    spacing: 1pt,
      image(
        "images/confusion_matrix_avg_f1_Couleur.png",
        width: 80%,
        fit: "contain",
      ),
      [Couleur],
    ),
  ),
)

== Résultats classification brute - 2
#grid(
  columns: (1fr, 1fr, 1fr),
  column-gutter: 16pt,
  stack(
      spacing: 1pt,
      image(
        "images/confusion_matrix_avg_f1_Forme_main.png",
        width: 80%,
        fit: "contain",
      ),
      [Forme main],
    ),
  stack(
    spacing: 1pt,
    image(
      "images/confusion_matrix_avg_f1_Pouces_distingues.png",
      width: 80%,
      fit: "contain",
    ),
    [Pouces distingues],
  ),
  stack(
    spacing: 1pt,
    image(
      "images/confusion_matrix_avg_f1_Doigts_indiv.png",
      width: 80%,
      fit: "contain",
    ),
    [Doigts indiv],
  ),
)

#grid(
  columns: (1fr, 1fr, 1fr),
  column-gutter: 32pt,
  stack(
    spacing: 12pt,
    image(
      "images/confusion_matrix_avg_f1_Mains.png",
      width: 80%,
      fit: "contain",
    ),
    [Mains],
  ),
  stack(
    spacing: 12pt,
    image(
      "images/confusion_matrix_avg_f1_Doigts.png",
      width: 80%,
      fit: "contain",
    ),
    [Doigts],
  ),
  
)

== Résultats classification brute - Classes impossibles
#stack(
  spacing: 16pt,
  grid(
    columns: (0.2fr, 0.2fr, 0.2fr),
    column-gutter: 16pt,
    stack(
      spacing: 1pt,
      image(
        "images/confusion_matrix_avg_f1_Symétrie.png",
        width: 70%,
        fit: "contain",
      ),
      [Symétrie],
    ),
    stack(
      spacing: 1pt,
      image(
        "images/confusion_matrix_avg_f1_Angle_des_coudes.png",
        width: 70%,
        fit: "contain",
      ),
      [Angle des coudes],
    ),
    stack(
      spacing: 1pt,
      image(
        "images/confusion_matrix_avg_f1_Bracelets.png",
        width: 70%,
        fit: "contain",
      ),
      [Bracelets],
    ),
  ),
  grid(
    columns: (0.2fr, 0.2fr, 0.2fr),
    column-gutter: 16pt,
    stack(
      spacing: 1pt,
      image(
        "images/confusion_matrix_avg_f1_Espacement_doigts.png",
        width: 70%,
        fit: "contain",
      ),
      [Espacement doigts],
    ),
    stack(
      spacing: 1pt,
      image(
        "images/confusion_matrix_avg_f1_Type_monu.png",
        width: 70%,
        fit: "contain",
      ),
      [Type monu],
    ),
  ),
)

== Essai: Outil de prétraitement

#grid(
  columns: (1fr, 1fr),
  column-gutter: 24pt,
  stack(
    spacing: 14pt,
    [*Outil de prétraitement*],

    [
      - Avec des points de guidage corrects, l'outil segemente correctement les signes.
      
      - Sur les images complexes, les points de guidage sont le plus souvent incorrects.
    ],

    grid(
      columns: (1fr, 1fr),
      column-gutter: 12pt,
      align: top,

      figure(
        image(
          "images/outi_good_exemple.png",
          height: 7cm,
          fit: "contain"
        ),
        caption: [Points de guidage corrects : segmentation réussie.]
      ),

      figure(
        image(
          "images/outil_bad_exemple.png",
          height: 7cm,
          fit: "contain"
        ),
        caption: [Points de guidage incorrects : segmentation erronée.]
      ),
    ),
  ),
  stack(
    spacing: 14pt,
    [*Résultats*],
    figure(
        image(
          "images/result_outil.png",
          height: 80%,
          fit: "contain"
        ),
        caption: [Points de guidage incorrects : segmentation erronée.]
      ),
  )
)

== Essai sur l’apprentissage métrique
#[
  #set text(size: 24pt)
  #set enum(spacing: 30pt)
  #set par(leading: 0.5em)
  #v(12pt)
  #cols()[
    *architecture du modèle*
    - MobileNetV2 pre-trained comme backbone pour l'extraction de caractéristiques
    - Enlever le top layer de classificateur
    - Projecter le vector (1280) de caractéristiques pour chaques attributs en dimension plus petite (32).

    *loss function*
    - similarity cosine du vector pour chaques attributs
  ][
    #figure(
      image(
        "images/mobilenetv2_fixed.png",
        width: 100%,
        fit: "contain"
      ),
      caption: ["architecture du modèle"]
    )
    
  ]
]


== Génération des cadres candidats
#[
  #set text(size: 24pt)
  #set enum(spacing: 30pt)
  #set par(leading: 0.5em)
  #figure(
      image(
        "images/localiser_candidats.png",
        height: 90%,
        fit: "contain"
      ),
      caption: ["Processus de détection ka potentiel"]
    )
]

== Un classifier binaire pour filter les cadres candidats

#[
  #set text(size: 24pt)
  #set enum(spacing: 30pt)
  #set par(leading: 0.5em)

  un modèle basé sur glyphnet pour classifier si un image est un ka.
  
  #figure(
      image(
        "images/ka_binary.png",
        height: 70%,
        fit: "contain"
      ),
      caption: ["Exemple de filter les candidats"]
    )

  *Données*
  536 image de ka, 1005 image de bruit, 20164 image de d'autres signe.
]

== Résultats pour localiser ka sur image
#[

  #set text(size: 24pt)
  #set enum(spacing: 30pt)
  #set par(leading: 0.5em)

  #cols()[
    #figure(
      image(
        "images/localiser_candidats_exemple.png",
        height: 90%,
        fit: "contain"
      ),
      caption: ["Exemple de générer les cadres de candidats"]
    )
  ][
    #figure(
      image(
        "images/localiser_exemple.png",
        height: 90%,
        fit: "contain"
      ),
      caption: ["Exemple de localiser les ka"]
    )
  ]
  
]


== Références

#[
  #set text(size: 16pt)
  #set par(leading: 0.65em, spacing: 1.5em)
  #v(40pt)
  #bibliography(
    "references.bib",
    title: none,
    style: "ieee",
  )
]
