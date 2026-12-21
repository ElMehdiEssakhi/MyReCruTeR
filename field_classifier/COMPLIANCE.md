# Avant tout usage de vrais CV (à faire par une personne habilitée)

Ce document est une liste de contrôle, pas un avis juridique.

- [ ] La finalité « classer les CV par domaine et développer un modèle » est
      compatible avec ce qui a été annoncé aux candidats (Loi 09-08).
- [ ] Déclaration ou autorisation CNDP vérifiée ; référence notée.
- [ ] Candidats dans l'UE : base légale RGPD, information, analyse d'impact si
      nécessaire. Le profilage en recrutement est sensible (AI Act : les outils
      de tri de candidatures sont classés à haut risque).
- [ ] Durée de conservation fixée ; procédure d'effacement (`private/mapping.csv`
      relie un identifiant aux fichiers ; réentraîner après effacement).
- [ ] Dossier de données chiffré, accès limité. Sous Windows, réglez les droits
      NTFS vous-même : le code ne le fait pas.
- [ ] Aucun envoi des CV, textes, modèle ou rapport à un service externe.

Puis créez `%CV_CLASSIFIER_DATA%/authorization.json` :

```json
{
  "approved": true,
  "approved_by": "",
  "approval_date": "AAAA-MM-JJ",
  "cndp_reference": "",
  "purpose": "",
  "retention_until": "AAAA-MM-JJ",
  "eu_candidates": false,
  "gdpr_legal_basis": ""
}
```
