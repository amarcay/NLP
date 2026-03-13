"""
Détecteur de noms de famille et prénoms
Basé sur Anonym-IA/V2-camembert-ner-pii-french
CamemBERT fine-tuné sur 57k exemples de documents juridiques français.

Labels du modèle utilisés :
  NOM_PERSONNE   → noms de famille
  PRENOM_PERSONNE → prénoms

Architecture :
  1. NameDetector       — inférence via pipeline HF (agrégation native)
  2. NameDatasetBuilder — construction du dataset de fine-tuning
  3. NameModelTrainer   — spécialisation sur Mac M4 (backend MPS)
"""

import json
import random
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv
load_dotenv()  # charge HF_TOKEN (et autres) depuis .env

import torch
import numpy as np
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
    pipeline,
)
import evaluate

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_MODEL = "Anonym-IA/V2-camembert-ner-pii-french"

# Labels du modèle correspondant aux noms de personnes
# Mapping vers nos labels canoniques exposés dans DetectedName
MODEL_LABEL_TO_CANONICAL = {
    "NOM_PERSONNE": "SURNAME",
    "PRENOM_PERSONNE": "GIVENNAME",
}

# Labels pour le fine-tuning (format BIO attendu par la loss)
TARGET_LABELS = [
    "O",
    "B-NOM_PERSONNE",
    "I-NOM_PERSONNE",
    "B-PRENOM_PERSONNE",
    "I-PRENOM_PERSONNE",
]
LABEL2ID = {lbl: i for i, lbl in enumerate(TARGET_LABELS)}
ID2LABEL = {i: lbl for lbl, i in LABEL2ID.items()}

DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_OUTPUT_DIR = DATA_DIR / "models" / "name_detector"


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


DEVICE = get_device()
print(f"[device] {DEVICE}")


# ---------------------------------------------------------------------------
# 1. Inférence — NameDetector
# ---------------------------------------------------------------------------

@dataclass
class DetectedName:
    text: str
    label: str   # "SURNAME" ou "GIVENNAME"
    start: int   # offset caractère dans le texte source
    end: int
    score: float


class NameDetector:
    """
    Détecte prénoms et noms de famille dans un texte français.

    Utilise le pipeline HF avec aggregation_strategy="simple" :
    l'assemblage des tokens BIO en entités est géré nativement.
    Seuls NOM_PERSONNE et PRENOM_PERSONNE sont retournés.

    Exemple :
        detector = NameDetector()
        results = detector.predict("Jean Dupont a signé le contrat.")
        # [DetectedName(text='Jean', label='GIVENNAME', ...),
        #  DetectedName(text='Dupont', label='SURNAME', ...)]
    """

    def __init__(self, model_path: Optional[str] = None):
        path = model_path or BASE_MODEL
        device_arg = 0 if DEVICE == "cuda" else (-1 if DEVICE == "cpu" else DEVICE)

        self._pipe = pipeline(
            "ner",
            model=path,
            tokenizer=path,
            aggregation_strategy="simple",
            device=device_arg,
        )

    def predict(self, text: str, threshold: float = 0.5) -> list[DetectedName]:
        """
        Retourne les entités NOM_PERSONNE / PRENOM_PERSONNE détectées.

        Args:
            text:      texte à analyser
            threshold: score minimum pour retenir une entité (défaut 0.5)
        """
        raw = self._pipe(text)
        results: list[DetectedName] = []

        for ent in raw:
            group = ent["entity_group"]
            if group not in MODEL_LABEL_TO_CANONICAL:
                continue
            if ent["score"] < threshold:
                continue
            results.append(
                DetectedName(
                    text=ent["word"].strip(),
                    label=MODEL_LABEL_TO_CANONICAL[group],
                    start=ent["start"],
                    end=ent["end"],
                    score=float(ent["score"]),
                )
            )

        return results

    def predict_batch(self, texts: list[str], **kwargs) -> list[list[DetectedName]]:
        return [self.predict(t, **kwargs) for t in texts]

    def anonymize(self, text: str, threshold: float = 0.5) -> tuple[str, dict[str, str]]:
        """
        Remplace les noms détectés par des marqueurs [SURNAME1], [GIVENNAME1]…
        Retourne (texte_anonymisé, mapping marqueur→valeur_originale).
        """
        entities = sorted(
            self.predict(text, threshold=threshold),
            key=lambda e: e.start,
            reverse=True,
        )
        counters: dict[str, int] = {}
        mapping: dict[str, str] = {}
        result = text

        for ent in entities:
            counters[ent.label] = counters.get(ent.label, 0) + 1
            marker = f"[{ent.label}{counters[ent.label]}]"
            mapping[marker] = ent.text
            result = result[: ent.start] + marker + result[ent.end :]

        return result, mapping


# ---------------------------------------------------------------------------
# 2. Construction du dataset — NameDatasetBuilder
# ---------------------------------------------------------------------------

_TEMPLATES = [
    "Bonjour, je m'appelle {prenom} {nom}.",
    "Je m'appelle {prenom} {nom} et je suis avocat.",
    "Mon nom est {nom} et mon prénom est {prenom}.",
    "{prenom} {nom} est présent à la réunion.",
    "Veuillez contacter {prenom} {nom} pour plus d'informations.",
    "La candidate {prenom} {nom} a été retenue.",
    "Signature : {nom}, {prenom}.",
    "Monsieur {nom} {prenom} a soumis sa candidature.",
    "Je soussigné {prenom} {nom} déclare que...",
    "{nom} {prenom}, né le 3 mars 1990.",
    "L'auteur {prenom} {nom} a publié cet article.",
    "Ce rapport concerne {prenom} {nom}.",
    "Merci, {prenom}.",
    "M. {nom} a appelé ce matin.",
    "Mme {nom} est arrivée à 9h.",
    "Prénom : {prenom} — Nom : {nom}.",
    "Le mandataire {prenom} {nom} agit au nom de la société.",
    "Attendu que {nom} {prenom} demeurant à Paris...",
    "Le demandeur {prenom} {nom} sollicite...",
    "Par acte notarié, {prenom} {nom} a cédé ses parts.",
    "Il s'appelle {prenom} {nom}.",
    "Elle s'appelle {prenom} {nom}.",
    "Identité : {prenom} {nom}.",
    "Nom : {nom}, Prénom : {prenom}.",
    "Le client {prenom} {nom} a réglé sa facture.",
    "Dossier de {prenom} {nom}, référence 2024.",
    "Copie transmise à {prenom} {nom}.",
    "{prenom} {nom} a été convoqué le 15 mars.",
    "Objet : dossier {nom} {prenom}.",
    "Contact : {prenom} {nom}, tél. 06 12 34 56 78.",
]

_NEGATIVES = [
    "Le soleil se couche à l'horizon.",
    "La réunion est prévue pour lundi prochain.",
    "Veuillez envoyer le document par email.",
    "Le projet avance conformément au planning.",
    "Les résultats seront publiés en fin de semaine.",
    "Attendu que la société a manqué à ses obligations contractuelles.",
    "Par ces motifs, le tribunal déclare la résiliation du contrat.",
    "La facture n° 2024-0042 a été réglée le 15 janvier.",
]


@dataclass
class NameDatasetBuilder:
    """
    Construit un dataset de fine-tuning annoté BIO.

    Sources :
      - phrases synthétiques générées depuis names.json
      - exemples négatifs sans entités nommées
    """

    prenoms_path: Path = DATA_DIR / "raw" / "prenoms.json"
    noms_path: Path = DATA_DIR / "raw" / "noms_originenom.json"
    output_path: Path = DATA_DIR / "processed" / "name_detection_dataset.json"
    n_synthetic: int = 2000
    test_ratio: float = 0.15
    seed: int = 42

    def _load_names(self) -> tuple[list[str], list[str]]:
        with open(self.prenoms_path) as f:
            prenoms_raw = json.load(f)
        with open(self.noms_path) as f:
            noms_raw = json.load(f)

        # Capitalise : "ásgeirr" → "Ásgeirr", "martin" → "Martin"
        prenoms = list({e["name"].capitalize() for e in prenoms_raw if e.get("name")})
        noms = list({e["name"].capitalize() for e in noms_raw if e.get("name")})

        return prenoms, noms

    def _tokenize_and_label(
        self,
        tokenizer,
        text: str,
        prenom: Optional[str],
        nom: Optional[str],
    ) -> dict:
        """
        Tokenise le texte et aligne les labels BIO par offset caractère.
        CamemBERT utilise SentencePiece : offset_mapping est fiable.
        """
        encoding = tokenizer(
            text,
            truncation=True,
            max_length=128,
            return_offsets_mapping=True,
        )
        offsets = encoding["offset_mapping"]

        # Spans caractère des entités dans le texte
        prenom_span = None
        nom_span = None
        if prenom:
            i = text.find(prenom)
            if i != -1:
                prenom_span = (i, i + len(prenom))
        if nom:
            i = text.find(nom)
            if i != -1:
                nom_span = (i, i + len(nom))

        labels = []
        for tok_start, tok_end in offsets:
            # Token spécial (offset 0,0)
            if tok_start == 0 and tok_end == 0:
                labels.append(-100)
                continue

            label = "O"

            if prenom_span:
                ps, pe = prenom_span
                if tok_start >= ps and tok_end <= pe:
                    label = "B-PRENOM_PERSONNE" if tok_start == ps else "I-PRENOM_PERSONNE"

            if nom_span and label == "O":
                ns, ne = nom_span
                if tok_start >= ns and tok_end <= ne:
                    label = "B-NOM_PERSONNE" if tok_start == ns else "I-NOM_PERSONNE"

            labels.append(LABEL2ID.get(label, 0))

        result = {k: v for k, v in encoding.items() if k != "offset_mapping"}
        result["labels"] = labels
        return result

    def build(self, tokenizer) -> DatasetDict:
        """Génère, tokenise et retourne le DatasetDict train/test."""
        random.seed(self.seed)
        prenoms, noms = self._load_names()

        if not prenoms or not noms:
            raise ValueError(
                f"Impossible de charger les noms depuis "
                f"{self.prenoms_path} / {self.noms_path}"
            )

        print(f"[dataset] {len(prenoms)} prénoms, {len(noms)} noms chargés")

        examples = []
        for _ in range(self.n_synthetic):
            tpl = random.choice(_TEMPLATES)
            pn = random.choice(prenoms)
            nm = random.choice(noms)

            if "{prenom}" in tpl and "{nom}" in tpl:
                text = tpl.format(prenom=pn, nom=nm)
                ex = self._tokenize_and_label(tokenizer, text, pn, nm)
            elif "{prenom}" in tpl:
                text = tpl.format(prenom=pn)
                ex = self._tokenize_and_label(tokenizer, text, pn, None)
            else:
                text = tpl.format(nom=nm)
                ex = self._tokenize_and_label(tokenizer, text, None, nm)

            examples.append(ex)

        # Exemples négatifs : ~10% du dataset
        n_neg = self.n_synthetic // 10
        for neg in (_NEGATIVES * ((n_neg // len(_NEGATIVES)) + 1))[:n_neg]:
            examples.append(self._tokenize_and_label(tokenizer, neg, None, None))

        random.shuffle(examples)
        split = int(len(examples) * (1 - self.test_ratio))
        train_data, test_data = examples[:split], examples[split:]

        print(f"[dataset] {len(train_data)} train, {len(test_data)} test")

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w") as f:
            json.dump({"train": train_data, "test": test_data}, f)

        return DatasetDict(
            {
                "train": Dataset.from_list(train_data),
                "test": Dataset.from_list(test_data),
            }
        )


# ---------------------------------------------------------------------------
# 3. Fine-tuning — NameModelTrainer
# ---------------------------------------------------------------------------

@dataclass
class NameModelTrainer:
    """
    Fine-tune V2-camembert-ner-pii-french pour se spécialiser sur
    NOM_PERSONNE / PRENOM_PERSONNE uniquement.

    Architecture CamemBERT (RoBERTa) :
      - couches : roberta.encoder.layer.{0..11}
      - embeddings : roberta.embeddings.*

    Stratégie Mac M4 (MPS) :
      - batch 8 + gradient_accumulation 4 → batch effectif 32
      - gel des 6 premières couches encoder
      - 5 époques, lr 2e-5, pas de fp16
    """

    output_dir: Path = MODEL_OUTPUT_DIR
    num_train_epochs: int = 5
    per_device_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    freeze_base_layers: int = 6
    seed: int = 42

    def _freeze_layers(self, model) -> None:
        """Gèle embeddings + premières couches encoder de CamemBERT."""
        frozen = 0
        for name, param in model.named_parameters():
            # CamemBERT : roberta.embeddings.* et roberta.encoder.layer.N.*
            if "roberta.embeddings" in name:
                param.requires_grad = False
                frozen += 1
            elif "roberta.encoder.layer." in name:
                layer_num = int(name.split("roberta.encoder.layer.")[1].split(".")[0])
                if layer_num < self.freeze_base_layers:
                    param.requires_grad = False
                    frozen += 1

        trainable = sum(p.requires_grad for p in model.parameters())
        total = sum(1 for _ in model.parameters())
        print(f"[freeze] {frozen} groupes gelés — {trainable}/{total} params entraînables")

    def _compute_metrics(self, p, label_names: list[str]):
        seqeval = evaluate.load("seqeval")
        predictions, labels = p
        predictions = np.argmax(predictions, axis=2)

        true_preds = [
            [label_names[pred] for pred, lbl in zip(pr, lb) if lbl != -100]
            for pr, lb in zip(predictions, labels)
        ]
        true_labels = [
            [label_names[lbl] for lbl in lb if lbl != -100]
            for lb in labels
        ]

        res = seqeval.compute(predictions=true_preds, references=true_labels)
        return {
            "precision": res["overall_precision"],
            "recall": res["overall_recall"],
            "f1": res["overall_f1"],
            "accuracy": res["overall_accuracy"],
        }

    def train(self, dataset: DatasetDict):
        """Lance le fine-tuning et sauvegarde le modèle."""
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

        # CamemBERT ancien checkpoint : LayerNorm utilise beta/gamma
        # au lieu de weight/bias → on renomme les clés avant chargement.
        # On exclut aussi le classifier (taille 79→5) pour éviter le size mismatch.
        from transformers import AutoConfig
        import huggingface_hub
        import safetensors.torch as sf_torch

        ckpt_path = huggingface_hub.snapshot_download(BASE_MODEL)
        raw = sf_torch.load_file(f"{ckpt_path}/model.safetensors")
        weights = {
            k.replace(".beta", ".bias").replace(".gamma", ".weight"): v
            for k, v in raw.items()
            if not k.startswith("classifier.")  # tête réinitialisée intentionnellement
        }
        config = AutoConfig.from_pretrained(BASE_MODEL)
        config.num_labels = len(TARGET_LABELS)
        config.id2label = ID2LABEL
        config.label2id = LABEL2ID
        model = AutoModelForTokenClassification.from_config(config)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        classifier_missing = [k for k in missing if "classifier" in k]
        other_missing = [k for k in missing if "classifier" not in k]
        print(f"[load] classifier réinitialisé ({len(classifier_missing)} clés), "
              f"autres manquants={len(other_missing)}, inattendus={len(unexpected)}")
        self._freeze_layers(model)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=self.num_train_epochs,
            per_device_train_batch_size=self.per_device_batch_size,
            per_device_eval_batch_size=self.per_device_batch_size * 2,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            learning_rate=self.learning_rate,
            warmup_ratio=self.warmup_ratio,
            weight_decay=0.01,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            logging_steps=50,
            seed=self.seed,
            fp16=False,   # MPS ne supporte pas fp16
            bf16=False,
            dataloader_num_workers=0,  # évite les conflits fork/MPS
            report_to="none",
        )

        collator = DataCollatorForTokenClassification(tokenizer)
        label_names = list(ID2LABEL.values())

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["test"],
            processing_class=tokenizer,
            data_collator=collator,
            compute_metrics=lambda p: self._compute_metrics(p, label_names),
        )

        print("[train] Démarrage du fine-tuning...")
        trainer.train()

        model.save_pretrained(str(self.output_dir))
        tokenizer.save_pretrained(str(self.output_dir))
        print(f"[train] Modèle sauvegardé dans {self.output_dir}")

        return model


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

_DEMO_TEXTS = [
    "Bonjour, je m'appelle Jean Dupont.",
    "La candidate Marie-Claire Martin a été sélectionnée.",
    "Veuillez contacter le service client.",
    "M. Bernard a signé le contrat avec Isabelle Moreau.",
    "Attendu que Dupont Jean demeurant au 42 rue de la Paix, Paris...",
]


def demo_inference(model_path: Optional[str] = None) -> None:
    detector = NameDetector(model_path=model_path)
    for text in _DEMO_TEXTS:
        entities = detector.predict(text)
        tags = [(e.label, e.text, f"{e.score:.2f}") for e in entities]
        print(f"  {text!r}")
        print(f"  → {tags}\n")


def demo_anonymize(model_path: Optional[str] = None) -> None:
    detector = NameDetector(model_path=model_path)
    text = (
        "Jean Dupont, demeurant au 42 rue de la République, 75011 Paris, "
        "a mandaté Isabelle Moreau pour le représenter."
    )
    anonymized, mapping = detector.anonymize(text)
    print(f"  Original  : {text}")
    print(f"  Anonymisé : {anonymized}")
    print(f"  Mapping   : {mapping}\n")


def run_fine_tuning() -> None:
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    builder = NameDatasetBuilder()
    dataset = builder.build(tokenizer)
    trainer = NameModelTrainer()
    trainer.train(dataset)
    print("\n[eval] Test du modèle fine-tuné :")
    demo_inference(model_path=str(MODEL_OUTPUT_DIR))


if __name__ == "__main__":
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "infer"

    if cmd == "train":
        run_fine_tuning()
    elif cmd == "anonymize":
        print("=== Démonstration anonymisation ===\n")
        demo_anonymize()
    elif cmd == "infer-ft":
        print("=== Inférence avec le modèle fine-tuné ===\n")
        demo_inference(model_path=str(MODEL_OUTPUT_DIR))
    else:
        print("=== Inférence avec le modèle de base ===\n")
        demo_inference()
