#import "@preview/touying:0.7.4": *
#import themes.simple: *

#let presentation-info = (
  title: [Projet IMAGE — Hiéroglyphes],
  subtitle: [Oral 18 Nov 2026],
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

== Le jeu de données

#grid(
  columns: (1.6fr, 1fr, 1fr),
  gutter: 12pt,
  align: horizon, 
  [
    - Les images ne font pas toutes la même taille/format
    - Certaines ont beaucoup d'imperfections
    - Elles sont très peu nombreuses
    - Certaines ont beaucoup de caractéristiques
  ],

  stack(
    dir: ttb,
    spacing: 2pt,
    image("images/CK_140.png", width: 100%, height: 42%, fit: "contain"),
    image("images/TT_55_1.png", width: 150%, height: 42%, fit: "contain"),
  ),

  image("images/KIU_556_2.png", width: 100%, height: 86%, fit: "contain")
)

== Nos solutions

#grid(
  columns: (1fr, 1fr, 1fr),
  column-gutter: 18pt,

  card(
    [1 · Imagettes hétérogènes],
    grid(
      columns: (0.25fr, 0.25fr),
      column-gutter: 6pt,
      image("images/KIU_2072.png", width: 100%),
      image("images/KIU_2072_flip_1.png", width: 100%)
    ),
    [Taille et format des imagettes différents.],
    [Resize et padding pour tout ramener à la taille minimale
      _(à tester : taille maximale / arbitraire)_.],
    todo: [Padding avec du bruit gaussien.],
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
    [Prétraiter les images à la main.],
    todo: [Finir un outil de prétraitement.],
  ),

  card(
    [3 · Trop de caractéristiques],
    [],
    [Grand nombre de caractéristiques.],
    [Un modèle spécialisé par caractéristique.],
  ),
)

== Nos résultats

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
    spacing: 2pt,
    [*Premier CNN - résultats variés...*],
    grid(
      columns: (0.25fr, 0.25fr),
      column-gutter: 6pt,
      stack(
        image(
          "images/kanet_confusion_matrix_Combinaison_30e_1.png",
          width: 100%,
          fit: "contain",
        ),
        image(
          "images/kanet_confusion_matrix_Couleur_30e_1.png",
          width: 100%,
          fit: "contain",
        )
      ),
      stack(
        image(
          "images/kanet_confusion_matrix_Mains_30e_1.png",
          width: 100%,
          fit: "contain",
        ),
        image(
          "images/kanet_confusion_matrix_Type_monu_30e_1.png",
          width: 100%,
          fit: "contain",
        )
      ),
    ),
  ),
)

== Conclusion et Prochaines étapes

#[
  #set text(size: 24pt)
  #set enum(spacing: 30pt)
  #set par(leading: 0.5em)
  #v(12pt)

  + Finir l'outil de prétraitement des données

  + Étudier les méthodes d’apprentissage adaptées à un faible nombre d’exemples.

  + Considérer les solutions de détection de formes généralistes

  + Explorer la méthode de Metric Learning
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
