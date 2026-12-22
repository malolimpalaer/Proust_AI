# Marcel Proust — conversation vocale temps réel

Un Proust local : vous parlez au micro (ou vous écrivez), il vous répond avec
sa voix clonée, et il se souvient de vous d'une conversation à l'autre.

```
micro  →  transcription  →  Gemma 2 9B + LoRA Proust  →  XTTS-v2  →  audio
   ou texte                                                        + sous-titres
```

Tout tourne en local, sur votre RTX 3060, sans cloud.

---

## Démarrage

Double-cliquez sur :

```
C:\AI\Proust_AI\Demarrer_Proust.bat
```

Puis, dans le navigateur qui s'ouvre :

1. Cliquez sur le **micro** (ou appuyez sur **Espace**).
2. Parlez. La détection de silence envoie la phrase toute seule.
3. Proust répond à voix haute, sa réponse s'écrit à l'écran.

Vous pouvez aussi **taper** un message dans le champ en bas : il répond de
la même façon, à voix haute.

Pour arrêter : `Arreter_Proust.bat` (ou fermez les deux fenêtres).

Premier lancement : 1 à 3 minutes (chargement du modèle). Ensuite ~30 s.

---

## Organisation des dossiers

```
C:\AI\Proust_AI\                  LE CERVEAU (Gemma 2 9B + LoRA)
├── Demarrer_Proust.bat           lancement en un clic
├── Arreter_Proust.bat            arrêt propre des deux serveurs
├── Lire_moi.md                   ce fichier
├── app\                          le code qui tourne
│   ├── voice_server.py           serveur principal (API + page)
│   ├── proust_engine.py          chargement du modèle, persona, streaming
│   ├── memory.py                 mémoire des conversations (JSON)
│   ├── server.py                 ancien serveur texte seul
│   └── chat.py, app.py, ...      utilitaires
├── web\                          les interfaces
│   ├── voice.html                l'appel vidéo (interface principale)
│   └── index.html                ancienne interface texte
├── models\                       les adaptateurs LoRA
│   ├── proust-model-v4\          version utilisée
│   └── proust-model-v1..v3\      archives
├── assets\                       portraits de Proust
├── data\sessions\                mémoire persistante (1 fichier JSON / session)
├── logs\                         journaux des serveurs
├── tests\                        scripts de test et de mesure
├── training\                     datasets et scripts d'entraînement
├── archive\                      anciens fichiers (wav, venv obsolète)
├── tmp\                          fichiers audio temporaires
└── .venv\                        environnement Python du cerveau

C:\AI\Proust_Voice\               LA VOIX (XTTS-v2)
├── app\tts_server.py             service de synthèse vocale (port 5002)
├── voices\proust_reference_10s.wav  échantillon de voix (10 s, référence)
├── voices\proust_reference.wav      version longue (30 s)
├── cache\                        WAV déjà synthétisés
├── logs\                         journaux
├── tests\                        test de synthèse
├── tools\                        fabrication de la voix de référence
└── .venv\                        environnement Python de la voix
```

Les deux environnements sont **volontairement séparés** : la voix a besoin de
`transformers < 5` et d'un vieux `torch`, le cerveau de `transformers 5` et
d'Unsloth. Les mélanger casse l'un ou l'autre.

---

## URLs

| Service | Adresse |
|---|---|
| Interface d'appel | http://127.0.0.1:8000 |
| Ancienne interface texte | http://127.0.0.1:8000/classic |
| Santé du cerveau | http://127.0.0.1:8000/api/health |
| Santé de la voix | http://127.0.0.1:5002/health |

---

## L'interface

C'est l'interface d'origine du projet, avec la voix intégrée :

- **Taper** : le champ en bas envoie un message écrit. Proust répond toujours
  à voix haute, même quand vous écrivez.
- **Parler** : le bouton micro (à gauche du champ) active l'écoute en continu.
  La détection de silence envoie la phrase toute seule ; vous pouvez
  l'interrompre en reprenant la parole.
- La réponse s'écrit au fil de l'eau dans la bulle de Proust, et sa voix se
  joue en même temps (un WAV par phrase, enchaînés).
- Le bouton haut-parleur (en haut) coupe ou remet le son.
- Les sélecteurs du bas règlent la longueur de la réponse : **Courte** (deux
  phrases, idéal pour la voix), **Normale**, **Longue**.
- Le menu (en haut à gauche) liste vos conversations ; chacune garde sa
  mémoire côté serveur. Le `+` ouvre une nouvelle conversation.

Le premier son arrive en général 3 à 5 s après la fin de votre phrase : le
texte se génère en continu, phrase par phrase, et la voix part dès la première
phrase terminée.

> L'onglet doit rester visible : un onglet en arrière-plan gèle
> `requestAnimationFrame`, donc la détection de parole au micro.

---

## Mémoire

Chaque conversation est un fichier dans `data\sessions\`. Les faits confiés
(prénom, âge, ville, métier, goûts, notes) sont extraits automatiquement et
réinjectés dans le prompt au tour suivant.

Exemple :

> — Je m'appelle Malo, j'habite à Lyon.
> — *(plus tard)* Quel est mon prénom ?
> — Vous m'avez dit vous appeler Malo.

Bouton **Mémoire** dans l'interface : voir, changer de conversation, tout oublier.

---

## Réglages utiles (variables d'environnement)

| Variable | Effet | Défaut |
|---|---|---|
| `PROUST_PORT` | port du serveur principal | `8000` |
| `TTS_PORT` | port du service vocal | `5002` |
| `TTS_URL` | adresse du service vocal vue par le cerveau | `http://127.0.0.1:5002` |
| `PROUST_MODEL_DIR` | autre dossier de modèle | `models\proust-model-v4` |
| `PROUST_OPEN_BROWSER` | `0` pour ne pas ouvrir le navigateur | `1` |
| `PROUST_VOICE_REF` | autre échantillon de voix | `voices\proust_reference_10s.wav` |
| `STT_LANGUAGE` | langue de la reconnaissance (secours Google) | `fr-FR` |
| `WHISPER_MODEL` | taille du modèle de transcription | `small` |
| `WHISPER_DEVICE` | `cuda` ou `cpu` | `cuda` |
| `WHISPER_BEAM` | faisceau de décodage (1 = plus rapide, 5 = plus sûr) | `5` |
| `TTS_TIMEOUT` | attente max d'une phrase chantée par XTTS (s) | `60` |
| `PROUST_MAX_SEQ` | longueur de contexte du cerveau | `2048` |

---

## Dépannage

- **Le micro ne s'active pas** : autorisez le microphone pour `localhost`
  dans Chrome ou Edge (HTTPS n'est pas nécessaire sur localhost).
- **Pas de son** : vérifiez que le service vocal répond sur le port 5002 ;
  sinon l'interface bascule sur la voix française du navigateur.
- **Le modèle ne charge pas** : regardez `logs\voice_server.log`.
- **La voix s'arrête ou met une éternité** : la carte graphique est saturée.
  Le cerveau occupe ≈ 6,4 Go, la voix ≈ 1,9 Go, la transcription ≈ 0,5 Go sur
  12 Go. Fermez Blender, les jeux, les navigateurs lourds et les fonds
  d'écran animés : sous ~1 Go de libre, Windows met la VRAM sur le disque et
  une phrase peut prendre plusieurs minutes.
- **Transcription qui invente des phrases** : Whisper hallucine sur le silence.
  Les formules parasites (« Sous-titres réalisés par… », « Amara.org ») et les
  fichiers trop courts/faibles sont désormais filtrés et ignorés.

---

## Technique

- **Cerveau** : `unsloth/gemma-2-9b-it-bnb-4bit` + adaptateur LoRA `proust-model-v4`,
  4 bits, streaming token par token.
- **Voix** : XTTS-v2 (`coqui-tts 0.28`), clonage par `speaker_wav` sur un
  enregistrement de Jean-Pierre Baillot lisant Proust (LibriVox / Littérature
  Audio, CC BY 4.0).
- **Découpage** : le flux de tokens est découpé en phrases (puis en segments
  courts aux virgules) pour que le premier son arrive vite. La voix s'arrête
  après deux phrases (ou trois morceaux) : inutile d'attendre la fin d'un
  paragraphe.
- **Transcription** : `faster-whisper` (Whisper `small`, GPU, int8) avec
  amorçage Proust et mots-clés ; Google n'est qu'un secours.
- **Latence** : ~0,5 s de transcription, ~1,1 s avant le premier mot,
  ~4 s avant le premier son sur la RTX 3060.
- **Interface** : HTML/CSS/JS pur, Web Audio, détection de silence, file
  d'attente audio, saisie texte ou micro, sous-titres au fil de la réponse.
