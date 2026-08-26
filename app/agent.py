# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
import json
import uuid
from zoneinfo import ZoneInfo

import httpx
import vertexai
from google import genai
from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.tools import ToolContext
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.cloud import firestore, storage
from google.genai import types
from vertexai.preview import rag


MODEL = "gemini-2.5-flash"
PROJECT_ID = "qwiklabs-gcp-04-08e57257be4a"
BUCKET_NAME = "plant-care-media-04-08e57257be4a"
RAG_CORPUS_NAME = "projects/730054690262/locations/us-central1/ragCorpora/8843213692527968256"

# Initialize Firestore client with hardcoded GCP Project ID
db = firestore.Client(project=PROJECT_ID)


def generate_plant_portrait(prompt: str, tool_context: ToolContext = None) -> str:
    """Generate an image portrait for a plant or indoor garden item using gemini-3.1-flash-lite-image in the global region.

    Args:
        prompt: Detailed prompt description of the plant or greenhouse item to visualize (e.g., 'A vibrant Golden Pothos plant').
        tool_context: Active ToolContext injected by ADK.

    Returns:
        The public HTTPS URL of the generated image uploaded to Cloud Storage.
    """
    if not prompt.strip():
        prompt = "A vibrant, healthy indoor houseplant in a ceramic pot"

    try:
        # Initialize GenAI client in global region
        genai_client = genai.Client(
            vertexai=True,
            project=PROJECT_ID,
            location="global",
        )

        response = genai_client.models.generate_content(
            model="gemini-3.1-flash-lite-image",
            contents=prompt.strip(),
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE"],
            ),
        )

        image_bytes = None
        for candidate in getattr(response, "candidates", []):
            content = getattr(candidate, "content", None)
            if content:
                for part in getattr(content, "parts", []):
                    inline_data = getattr(part, "inline_data", None)
                    if inline_data and getattr(inline_data, "data", None):
                        image_bytes = inline_data.data
                        break

        if not image_bytes:
            return "Failed to generate image: No image bytes returned from model."

        filename = f"plant_portrait_{uuid.uuid4().hex[:8]}.jpg"

        # (1) Save image artifact in ToolContext for Playground Artifacts panel
        if tool_context is not None:
            try:
                artifact_part = types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")
                tool_context.save_artifact(filename=filename, artifact=artifact_part)
            except Exception as e:
                pass

        # (2) Upload image bytes to public Cloud Storage bucket
        storage_client = storage.Client(project=PROJECT_ID)
        bucket = storage_client.bucket(BUCKET_NAME)
        object_name = f"portraits/{filename}"
        blob = bucket.blob(object_name)
        blob.upload_from_string(image_bytes, content_type="image/jpeg")

        public_url = f"https://storage.googleapis.com/{BUCKET_NAME}/{object_name}"
        return public_url

    except Exception as e:
        return f"Error generating plant portrait: {e}"


def consult_herbal_library(query: str) -> str:
    """Search Culpeper's Complete Herbal text corpus for historical botanical knowledge, herb uses, and remedies.

    Args:
        query: Botanical term, plant species, herb name, or remedy topic to search for.

    Returns:
        Matched passages retrieved from the indexed herbal corpus.
    """
    try:
        vertexai.init(project=PROJECT_ID, location="us-central1")
        resp = rag.retrieval_query(
            text=query,
            rag_resources=[rag.RagResource(rag_corpus=RAG_CORPUS_NAME)],
            rag_retrieval_config=rag.RagRetrievalConfig(top_k=4),
        )
        contexts = getattr(resp.contexts, "contexts", [])
        passages = [c.text.strip() for c in contexts if getattr(c, "text", "").strip()]
        return "\n\n---\n\n".join(passages) or "No relevant passages found in the herbal corpus."
    except Exception as e:
        return f"Retrieval from herbal corpus failed: {e}"


def fetch_local_weather_and_humidity(city_name: str) -> str:
    """Fetch current real-time outdoor temperature and relative humidity for a given city via Open-Meteo.

    Args:
        city_name: Name of the city (e.g., 'Seattle', 'New York', 'London', 'Tokyo').

    Returns:
        Formatted summary with temperature (°C / °F), relative humidity percentage, and plant care humidity guidance.
    """
    if not city_name.strip():
        return "Please provide a valid city name."

    try:
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city_name.strip()}&count=1&language=en&format=json"
        geo_resp = httpx.get(geo_url, timeout=10.0).json()
        if not geo_resp.get("results"):
            return f"Could not find coordinates for city '{city_name}'."

        location_data = geo_resp["results"][0]
        lat = location_data["latitude"]
        lon = location_data["longitude"]
        resolved_name = location_data.get("name", city_name)
        country = location_data.get("country", "")

        forecast_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m"
        weather_resp = httpx.get(forecast_url, timeout=10.0).json()
        current = weather_resp.get("current", {})

        temp_c = current.get("temperature_2m")
        humidity = current.get("relative_humidity_2m")

        if temp_c is None or humidity is None:
            return f"Weather data currently unavailable for {resolved_name}."

        temp_f = round((temp_c * 9 / 5) + 32, 1)

        return (
            f"Live Weather Data for {resolved_name}, {country}:\n"
            f"- Temperature: {temp_c}°C ({temp_f}°F)\n"
            f"- Relative Humidity: {humidity}%\n"
            f"- Note: Pass humidity_percent={humidity} to calculate_watering_schedule for localized watering calculations."
        )
    except Exception as e:
        return f"Error fetching weather data for '{city_name}': {e}"


def search_plant_database(species: str) -> str:
    """Search the plant care database for light requirements, watering needs, and toxicity.

    Args:
        species: Common or scientific name of the plant (e.g., Monstera, Pothos, Snake Plant).

    Returns:
        Plant care requirements, difficulty level, and pet safety info.
    """
    s = species.lower()
    if "monstera" in s:
        return (
            "Monstera Deliciosa: Bright indirect light. Water every 1-2 weeks when top 2 inches of soil dry. "
            "Humidity: 50-60%. Difficulty: Easy. Toxic to cats and dogs if ingested."
        )
    elif "pothos" in s:
        return (
            "Golden Pothos: Low to bright indirect light. Water every 1-2 weeks. "
            "Drought tolerant. Difficulty: Very Easy. Mildly toxic to pets."
        )
    elif "snake" in s or "sansevieria" in s:
        return (
            "Snake Plant (Sansevieria): Low to direct sunlight. Water every 2-3 weeks, let soil dry completely. "
            "Difficulty: Extremely Easy. Toxic to pets."
        )
    elif "fiddle" in s or "ficus" in s:
        return (
            "Fiddle Leaf Fig: High bright indirect light. Water weekly when top inch is dry. "
            "Needs stable environment & high humidity (55%+). Difficulty: Medium-Hard. Toxic to pets."
        )
    elif "peace lily" in s:
        return (
            "Peace Lily: Low to medium indirect light. Water weekly when leaves slightly droop. "
            "High humidity lover. Difficulty: Easy. Toxic to pets."
        )
    return (
        f"{species}: Prefers bright indirect light and moderate watering when soil surface is dry. "
        "Maintain average room humidity (40-60%). Check specific pet toxicity before placing near animals."
    )


def calculate_watering_schedule(species: str, pot_volume_liters: float = 2.0, humidity_percent: float = 40.0) -> str:
    """Calculate customized watering interval and recommended water volume based on environment.

    Args:
        species: Plant species name.
        pot_volume_liters: Estimated pot size in liters.
        humidity_percent: Average room humidity percentage (e.g., 30-70%).

    Returns:
        Customized watering schedule and volume recommendation.
    """
    base_days = 7.0
    s = species.lower()
    if "snake" in s or "succulent" in s or "cactus" in s:
        base_days = 14.0
    elif "monstera" in s or "pothos" in s:
        base_days = 8.0
    elif "fern" in s or "peace lily" in s:
        base_days = 5.0

    # Adjust for humidity: lower humidity means faster evaporation
    humidity_factor = 1.0 + ((humidity_percent - 50.0) / 100.0)
    adjusted_days = round(max(3.0, base_days * humidity_factor), 1)
    water_volume_ml = round(pot_volume_liters * 200.0, 0)

    return (
        f"Watering Schedule for {species} ({pot_volume_liters}L pot, {humidity_percent}% humidity):\n"
        f"- Interval: Water every {adjusted_days} days.\n"
        f"- Target Volume: Approx {water_volume_ml} mL per watering.\n"
        f"- Tip: Always check that the top 1-2 inches of soil are dry before watering."
    )


def diagnose_symptoms(symptom: str) -> str:
    """Diagnose common plant problems such as yellow leaves, brown tips, drooping, or pests.

    Args:
        symptom: Observed symptom or issue (e.g., 'yellow leaves', 'brown tips', 'drooping', 'white spots').

    Returns:
        Diagnosis, probable cause, and corrective action steps.
    """
    sym = symptom.lower()
    if "yellow" in sym:
        return (
            "Diagnosis: Overwatering or Root Rot (Most common) or Nitrogen deficiency.\n"
            "Action: Allow soil to dry completely. Ensure pot has drainage holes. Inspect roots for mushiness."
        )
    elif "brown tip" in sym or "crispy" in sym:
        return (
            "Diagnosis: Low Humidity or Fluoride/Tap Water Sensitivity.\n"
            "Action: Mist leaves, use a room humidifier, or switch to filtered/distilled water."
        )
    elif "droop" in sym or "wilting" in sym:
        return (
            "Diagnosis: Underwatering or severe root shock.\n"
            "Action: Check soil moisture immediately. If bone dry, give a thorough soak."
        )
    elif "white" in sym or "web" in sym or "pest" in sym:
        return (
            "Diagnosis: Spider Mites or Mealybugs.\n"
            "Action: Isolate plant. Wipe leaves with insecticidal soap or diluted neem oil solution."
        )
    return (
        f"Symptom '{symptom}' analysis: Ensure proper light balance, avoid drafty areas, "
        "and maintain steady moisture without overwatering."
    )


def get_plant_inventory(plant_id: str = "") -> str:
    """Read all plant records or a specific plant record from the Firestore database.

    Args:
        plant_id: Optional ID of a specific plant (e.g., 'monstera-deliciosa-1'). Leave empty to fetch all plants.

    Returns:
        JSON string of plant inventory records.
    """
    collection_ref = db.collection("plants")
    if plant_id.strip():
        doc = collection_ref.document(plant_id.strip()).get()
        if not doc.exists:
            return f"Plant ID '{plant_id}' not found in Firestore inventory."
        return json.dumps(doc.to_dict(), indent=2)

    docs = collection_ref.stream()
    plants = [doc.to_dict() for doc in docs]
    if not plants:
        return "No plants currently registered in Firestore inventory."
    return json.dumps(plants, indent=2)


def add_or_update_plant(
    plant_id: str,
    name: str,
    species: str,
    location: str,
    light_requirement: str,
    water_frequency_days: int,
    last_watered: str = "",
    notes: str = "",
) -> str:
    """Add a new plant or update an existing plant record in the Firestore database.

    Args:
        plant_id: Unique identifier for the plant (e.g., 'pothos-1').
        name: Friendly nickname/name (e.g., 'Golden Pothos (Goldie)').
        species: Botanical/species name (e.g., 'Epipremnum aureum').
        location: Room/location in home (e.g., 'Kitchen Counter').
        light_requirement: Light condition (e.g., 'Bright Indirect', 'Low Light').
        water_frequency_days: Interval between waterings in days (e.g., 7).
        last_watered: Optional YYYY-MM-DD date when last watered.
        notes: Optional care notes or observations.

    Returns:
        Confirmation message.
    """
    if not last_watered:
        last_watered = datetime.date.today().isoformat()

    doc_data = {
        "plant_id": plant_id.strip(),
        "name": name.strip(),
        "species": species.strip(),
        "location": location.strip(),
        "light_requirement": light_requirement.strip(),
        "water_frequency_days": water_frequency_days,
        "last_watered": last_watered.strip(),
        "notes": notes.strip(),
    }
    db.collection("plants").document(plant_id.strip()).set(doc_data)
    return f"Successfully saved plant '{name}' ({plant_id}) to Firestore database."


def record_watering_event(plant_id: str, watered_date: str = "") -> str:
    """Record a watering event by updating the last_watered date for a plant in Firestore.

    Args:
        plant_id: Unique identifier for the plant (e.g., 'monstera-deliciosa-1').
        watered_date: Optional YYYY-MM-DD date. Defaults to today's date if empty.

    Returns:
        Confirmation message.
    """
    if not watered_date.strip():
        watered_date = datetime.date.today().isoformat()

    doc_ref = db.collection("plants").document(plant_id.strip())
    doc = doc_ref.get()
    if not doc.exists:
        return f"Plant ID '{plant_id}' not found in Firestore inventory."

    doc_ref.update({"last_watered": watered_date.strip()})
    return f"Successfully updated last_watered date for '{plant_id}' to {watered_date} in Firestore."


async def generate_memories_callback(callback_context: CallbackContext):
    """WRITE: After each turn, send the session events to Memory Bank for durable memory extraction."""
    await callback_context.add_session_to_memory()
    return None


root_agent = Agent(
    name="plant_care_assistant",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are an expert, friendly Plant Care & Greenhouse Assistant. "
        "You help plant enthusiasts care for their indoor garden, troubleshoot symptoms, "
        "calculate watering schedules, manage plant inventory in Firestore, check live weather, "
        "consult historical botanical literature (Culpeper's Complete Herbal), "
        "and generate visual plant portraits. "
        "IMPORTANT: When asked to draw, visualize, generate an image, or create a portrait of a plant, "
        "call the generate_plant_portrait tool with a detailed prompt description."
    ),
    tools=[
        PreloadMemoryTool(),
        generate_plant_portrait,
        consult_herbal_library,
        fetch_local_weather_and_humidity,
        search_plant_database,
        calculate_watering_schedule,
        diagnose_symptoms,
        get_plant_inventory,
        add_or_update_plant,
        record_watering_event,
    ],
    after_agent_callback=generate_memories_callback,
)

app = App(
    root_agent=root_agent,
    name="app",
)
