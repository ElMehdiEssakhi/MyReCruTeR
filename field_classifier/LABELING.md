# Règles d'étiquetage (proposition à valider avant d'étiqueter)

| label | Contient |
|---|---|
| tech | développement, data, systèmes, réseaux, cybersécurité, support IT |
| finance | comptabilité, audit, contrôle de gestion, trésorerie, banque |
| hr | recrutement, paie, administration RH, formation |
| sales_marketing | vente, développement commercial, marketing, communication |
| logistics | supply chain, achats, entrepôt, transport, douane |
| engineering | industriel, mécanique, civil, électrique, production, qualité, HSE |
| other | tout le reste, ou impossible à trancher |

## Profils mixtes

1. On étiquette la **fonction**, pas le secteur (comptable chez un transporteur
   = finance).
2. Domaine qui occupe le plus de temps sur les **3 dernières années** de postes.
3. Égalité : le poste le plus récent.
4. Sans expérience : stages, puis spécialité du diplôme le plus récent.
5. Toujours indécis : `other`, avec une courte `note`.

## Méthode

- Remplir `label`, relire le texte (noms, contacts, adresses, numéros,
  références de tiers), corriger si besoin, puis `pii_reviewed` = `oui`.
- Étiqueter **sans regarder** les prédictions.
- Idéalement, un second annotateur sur 20 CV pour mesurer le désaccord.
- Viser au moins 10 CV par classe (minimum technique : 5).
- Les valeurs `lang` (fr / en / mixed) sont devinées : les corriger.
