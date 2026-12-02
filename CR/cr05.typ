#import "@preview/touying:0.7.4": *
#import themes.simple: *

#let presentation-info = (
  title: [Projet IMAGE — Hiéroglyphes],
  subtitle: [Compte rendu 5],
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

  + Repérer les zones susceptibles de contenir un signe ka à partir de la forme de ses traits.
  
  + Améliorer les modèles individuels

  + Améliorer l'augmentation des donées
]


== Repérer les signes ka potentiels dans une image

#[
  #set text(size: 24pt)
  #set enum(spacing: 30pt)
  #set par(leading: 0.5em)
  #v(12pt)
  #cols()[
    #set align(horizon)
    *Structure du signe ka*
    
    Le signe ka présente souvent une forme en U ouvert vers le haut, avec deux branches latérales et un trait horizontal à la base. Cette forme sert de guide pour repérer des zones candidates dans l’image binarisée.

  ][
    #figure(
      image(
        "images/ka_topologie.png",
        width: 100%,
        fit: "contain"
      ),
      caption: ["ka exemple"]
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

== Résultas de détection
#[
  #set text(size: 24pt)
  #set enum(spacing: 30pt)
  #set par(leading: 0.5em)

  #cols()[
    #v(24pt)
    *Cas de réussite*
    
    Les cadres couvrent bien les signes lorsque les contours gravés ou les ombres rendent les traits suffisamment visibles.

    #v(12pt)

    *Cas d’échec*
    
    Sur certains bas-reliefs peu contrastés, la binarisation coupe des traits ou les relie à la texture de la pierre. Le signe peut alors être manqué ou mal encadré.
    
  ][
    #figure(
      image(
        "images/localiser_exemple.png",
        height: 90%,
        fit: "contain"
      ),
      caption: ["Résultat de détection"]
    )
  ]
  
]

== Augmentations combinées
#[
  #set align(center)
  #grid(
    columns: (0.3fr, 0.3fr),
    column-gutter: 1pt,
    stack(
    spacing: 12pt,
      image(
        "images/KIU_633.png",
        width: 45%,
        fit: "contain",
      ),
      image(
        "images/KIU_633_flip_augment_all.png",
        width: 40%,
        fit: "contain",
      ),
    ),
    stack(
    spacing: 12pt,
      image(
        "images/TT_277_4.png",
        width: 40%,
        fit: "contain",
      ),
      image(
        "images/TT_277_4_flip_augment_all.png",
        width: 40%,
        fit: "contain",
      ),
    ),
  ),
]


== Classification indépendante des attributs : résultats-1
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

== Classification indépendante des attributs : résultats-2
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

== Classes non entrainable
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

#[
  #set align(center)
  #set text(size: 16pt)
  #v(12pt)
  Le nombre d’échantillons dans ces classes est insuffisant pour partitionner les données.
]


== Prochaines étapes

#[
  #set text(size: 24pt)
  #set enum(spacing: 30pt)
  #set par(leading: 0.5em)
  #v(12pt)

  + Préparer les données et utiliser GlyphNet existant pour entraîner un classificateur binaire afin de déterminer si une image représente le caractère Ka.

  + Poursuivre l’optimisation du modèle indépendant de classification des attributs.

  
  
]

