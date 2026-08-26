#!/usr/bin/env python3
"""Seed script for populating the Firestore plants collection."""

import sys
from google.cloud import firestore

PROJECT_ID = "qwiklabs-gcp-04-08e57257be4a"

SEED_PLANTS = [
    {
        "plant_id": "monstera-deliciosa-1",
        "name": "Monstera Deliciosa (Monty)",
        "species": "Monstera deliciosa",
        "location": "Living Room Window",
        "light_requirement": "Bright Indirect",
        "water_frequency_days": 7,
        "last_watered": "2026-08-20",
        "notes": "Thriving, new leaf unfurling.",
    },
    {
        "plant_id": "peace-lily-1",
        "name": "Peace Lily (Lily)",
        "species": "Spathiphyllum",
        "location": "Bedroom Shelf",
        "light_requirement": "Medium Low",
        "water_frequency_days": 5,
        "last_watered": "2026-08-22",
        "notes": "Droops slightly when thirsty.",
    },
    {
        "plant_id": "snake-plant-1",
        "name": "Snake Plant (Spike)",
        "species": "Sansevieria trifasciata",
        "location": "Hallway Corner",
        "light_requirement": "Low Light",
        "water_frequency_days": 14,
        "last_watered": "2026-08-15",
        "notes": "Very low maintenance, drought tolerant.",
    },
    {
        "plant_id": "fiddle-leaf-fig-1",
        "name": "Fiddle Leaf Fig (Figgy)",
        "species": "Ficus lyrata",
        "location": "Sunroom",
        "light_requirement": "Bright Direct",
        "water_frequency_days": 7,
        "last_watered": "2026-08-21",
        "notes": "Sensitive to cold drafts.",
    },
]


def seed_database():
    """Populate the 'plants' collection in Firestore."""
    print(f"Connecting to Firestore with hardcoded project ID: {PROJECT_ID}")
    db = firestore.Client(project=PROJECT_ID)
    collection_ref = db.collection("plants")

    for plant in SEED_PLANTS:
        doc_id = plant["plant_id"]
        collection_ref.document(doc_id).set(plant)
        print(f"  [+] Seeded plant: {doc_id} ({plant['name']})")

    print("✅ Firestore database seeding completed successfully!")


if __name__ == "__main__":
    seed_database()
