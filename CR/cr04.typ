#import "@preview/touying:0.7.4": *
#import themes.simple: *

#let presentation-info = (
  title: [Projet IMAGE — Hiéroglyphes],
  subtitle: [Compte rendu 4],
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

== Travail réalisé cette semaine

#[
  #set text(size: 23pt)
  #set par(leading: 0.5em)
  #set enum(spacing: 24pt)
  #v(10pt)

  + Améliorer le KaNet développé la semaine dernière.
  + Premier essaye sur l’apprentissage métrique par MobileNetV2

]


== Plus d'augmentations

#grid(
  columns: (0.4fr, 0.5fr),
  column-gutter: 32pt,
  image(
    "images/KIU_2072.png",
    width: 100%,
    fit: "contain",
  ),
  grid(
    columns: (0.5fr, 0.5fr),
    column-gutter: 6pt,
    stack(
      spacing: 12pt,
      image(
        "images/KIU_2072_flip_affine.png",
        width: 90%,
        fit: "contain",
      ),
      image(
        "images/KIU_2072_flip_brightness.png",
        width: 90%,
        fit: "contain",
      )
    ),
    stack(
      spacing: 12pt,
      image(
        "images/KIU_2072_flip_noise.png",
        width: 90%,
        fit: "contain",
      )
    ),
  ),
)

== Premiers résultats - 1

#grid(
  columns: (0.5fr, 0.5fr),
  column-gutter: 32pt,
  stack(
    spacing: 12pt,
    image(
      "images/combinaison_confusion_matrix_1.0acc_0.0027968590147793293loss.png",
      width: 90%,
      fit: "contain",
    ),
    [Combinaison],
  ),
  stack(
    spacing: 12pt,
    image(
      "images/couleur_confusion_matrix_0.8125acc_0.7157588005065918loss.png",
      width: 90%,
      fit: "contain",
    ),
    [Couleur],
  ),
)

== Premiers résultats - 2

#grid(
  columns: (0.5fr, 0.5fr),
  column-gutter: 32pt,
  stack(
    spacing: 12pt,
    image(
      "images/doigts_confusion_matrix_0.9473684210526315acc_0.4589272439479828loss.png",
      width: 90%,
      fit: "contain",
    ),
    [Doigts],
  ),
  stack(
    spacing: 12pt,
    image(
      "images/doigts_indiv_confusion_matrix_0.8947368421052632acc_0.4196632800525741loss.png",
      width: 90%,
      fit: "contain",
    ),
    [Doigts indiv],
  ),
)

== Premiers résultats - 3

#grid(
  columns: (0.5fr, 0.5fr),
  column-gutter: 32pt,
  stack(
    spacing: 12pt,
    image(
      "images/espacement_doigts_confusion_matrix_1.0acc_0.0loss.png",
      width: 90%,
      fit: "contain",
    ),
    [Espacement doigts],
  ),
  stack(
    spacing: 12pt,
    image(
      "images/mains_confusion_matrix_0.8947368421052632acc_0.6893610551855281loss.png",
      width: 90%,
      fit: "contain",
    ),
    [Mains],
  ),
)

== Premiers résultats - 4

#grid(
  columns: (0.5fr, 0.5fr),
  column-gutter: 32pt,
  stack(
    spacing: 12pt,
    image(
      "images/pavois_confusion_matrix_0.9473684210526315acc_0.14501060072430655loss.png",
      width: 90%,
      fit: "contain",
    ),
    [Pavois],
  ),
  stack(
    spacing: 12pt,
    image(
      "images/pouces_distingues_confusion_matrix_0.7368421052631579acc_1.4497444441443996loss.png",
      width: 90%,
      fit: "contain",
    ),
    [Pouces distingués],
  ),
)

== Premiers résultats - 4

#grid(
  columns: (0.5fr, 0.5fr),
  column-gutter: 32pt,
  stack(
    spacing: 12pt,
    image(
      "images/technique_confusion_matrix_0.5789473684210527acc_1.8348787152453472loss.png",
      width: 90%,
      fit: "contain",
    ),
    [Technique],
  ),
  stack(
    spacing: 12pt,
    image(
      "images/type_monu_confusion_matrix_1.0acc_0.0loss.png",
      width: 90%,
      fit: "contain",
    ),
    [Type monu],
  ),
)

== L’apprentissage métrique sur notre projet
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


== Prochaines étapes

#[
  #set text(size: 24pt)
  #set enum(spacing: 30pt)
  #set par(leading: 0.5em)
  #v(12pt)
  
  + Améliorer les modèles individuels
  
  + Continuer l'apprentissage métrique

  + Considérer les solutions de détection de formes généralistes
  
  + Poursuivre le développement de l'outil de préparation du jeu de données, puis entraîner le modèle sur ces données.
]

