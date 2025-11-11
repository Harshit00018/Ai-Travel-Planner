"""
Purpose:
- Load offline trip data from a multi-city JSON file.
- Let user choose which city to explore.
- "Train" lightweight heuristics from that city's data (compute averages).
- Plan a day-wise route (hotel -> POIs -> food/market -> hotel) constrained by:
    - user's budget
    - trip duration (days)
    - daily active time (hours)
- Uses only standard Python + `rich` for terminal output.
"""

import json
import math
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from rich import print
from rich.console import Console
from rich.prompt import Prompt, IntPrompt, Confirm
from rich.table import Table
from rich.panel import Panel


console = Console()

# ---------- Configurable parameters ----------
DEFAULT_DATA_FILE = "jaipur_data.txt"  # Multi-city dataset file
DAILY_ACTIVE_HOURS = 8.0  # working hours per day for visiting (visit + travel + food buffer)
SPEED_KMPH = 30.0  # average driving speed fallback
COST_PER_KM_BY_TIER = {"B": 8.0, "C": 18.0, "P": 45.0, "R": 90.0}  # rupees per km (approx for cab/private)
FOOD_BUFFER_HOURS = 0.75  # time reserved per day for meals (counts toward daily hours)
SAVE_SUMMARY_FILE = "trip_summary.txt"


# ---------- Utilities ----------
def load_json_file(filename: str) -> Any:
    if not os.path.exists(filename):
        console.print(f"[red]Data file not found: {filename}[/red]")
        sys.exit(1)
    with open(filename, "r", encoding="utf-8") as f:
        text = f.read()
    # allow trailing comments (strip double slash comments)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # try to remove C-style comments (//...) for robustness
        import re
        clean = re.sub(r"//.*?$", "", text, flags=re.MULTILINE)
        return json.loads(clean)


def get_city_data(all_data: Dict[str, Any], city_name: str) -> Optional[Dict[str, Any]]:
    """Extract data for a specific city from the multi-city dataset."""
    cities = all_data.get("cities", [])
    for city_data in cities:
        if city_data.get("city_name", "").lower() == city_name.lower():
            return city_data
    return None


def list_available_cities(all_data: Dict[str, Any]) -> List[str]:
    """Get list of all available cities in the dataset."""
    cities = all_data.get("cities", [])
    return [city.get("city_name", "") for city in cities if city.get("city_name")]


def haversine_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    # Calculate distance between two lat/lon points in kilometers
    lat1, lon1 = a
    lat2, lon2 = b
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    val = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(val))


def travel_time_hours(distance_km: float, speed_kmph: float = SPEED_KMPH) -> float:
    # Calculate travel time based on distance and assumed speed
    if speed_kmph <= 0:
        return distance_km / SPEED_KMPH
    return distance_km / speed_kmph


# ---------- "Training" (heuristic extraction) ----------
def train_from_data(data: Dict[str, Any], city_name: str) -> Dict[str, Any]:
    """
    Compute averages & useful statistics from the city's dataset.
    Returns a model dict with averages per category & price_tier.
    """
    model = {"by_category": {}, "by_tier": {}, "global": {}}
    categories = defaultdict(list)
    tiers = defaultdict(list)

    # Get city-specific key prefixes
    city_prefix = city_name.lower()
    poi_key = f"{city_prefix}_poi"
    food_key = f"{city_prefix}_food"
    hotel_key = f"{city_prefix}_hotels"

    # Aggregate data points for category/tier statistics
    for poi in data.get(poi_key, []):
        cat = poi.get("type", "Other")
        categories[cat].append(poi.get("time_hrs", 1.0))
        tiers[poi.get("fee_tier", "B")].append(poi.get("entry_fee_inr_approx", 0))

    for f in data.get(food_key, []):
        t = f.get("price_tier", "B")
        tiers[t].append(f.get("price_for_two_inr", 0))

    for h in data.get(hotel_key, []):
        t = h.get("price_tier", "B")
        tiers[t].append(h.get("base_rate_inr", 0))

    # Compute averages
    for cat, vals in categories.items():
        model["by_category"][cat] = {"avg_time_hrs": sum(vals) / len(vals) if vals else 1.0, "count": len(vals)}
    for t, vals in tiers.items():
        model["by_tier"][t] = {"avg_cost": (sum(vals) / len(vals)) if vals else 0.0, "count": len(vals)}

    # Global stats
    all_poi_times = [p.get("time_hrs", 1.0) for p in data.get(poi_key, [])]
    all_entry_fees = [p.get("entry_fee_inr_approx", 0) for p in data.get(poi_key, [])]
    model["global"]["avg_poi_time"] = sum(all_poi_times) / len(all_poi_times) if all_poi_times else 1.0
    model["global"]["avg_entry_fee"] = sum(all_entry_fees) / len(all_entry_fees) if all_entry_fees else 0.0
    console.print(f"[green]Training complete for {city_name}:[/green] extracted averages from the dataset.")
    return model


# ---------- Planner core ----------
class OfflineTripPlanner:
    def __init__(self, data: Dict[str, Any], model_stats: Dict[str, Any], city_name: str):
        self.data = data
        self.model = model_stats
        self.city_name = city_name
        city_prefix = city_name.lower()
        
        # Pre-process data for quick lookups by ID (city-specific keys)
        self.poi_by_id = {p["poi_id"]: p for p in data.get(f"{city_prefix}_poi", [])}
        self.hotel_by_id = {h["hotel_id"]: h for h in data.get(f"{city_prefix}_hotels", [])}
        self.food_by_id = {f["food_id"]: f for f in data.get(f"{city_prefix}_food", [])}
        
        # Route matrix lookup
        self.route_map = {}
        for r in data.get(f"{city_prefix}_route_matrix", []):
            key = (r.get("origin_id"), r.get("destination_id"))
            self.route_map[key] = r

    def pick_hotel_for_budget(self, budget: float, nights: int, preferred_tier: Optional[str] = None) -> Dict[str, Any]:
        """Chooses the best hotel based on budget and user preference."""
        hotels = list(self.hotel_by_id.values())
        hotels_sorted = sorted(hotels, key=lambda x: (x.get("price_tier", "B"), x.get("base_rate_inr", 0)))
        
        per_night = budget / max(1, nights)
        
        if preferred_tier:
            candidates = [h for h in hotels if h.get("price_tier") == preferred_tier]
            candidates = sorted(candidates, key=lambda x: (abs(x["base_rate_inr"] - per_night), -x.get("rating", 0)))
            if candidates:
                return candidates[0]
        
        # Auto-select: pick a hotel whose base rate is <= per_night, prioritizing rating
        candidates = [h for h in hotels if h.get("base_rate_inr", float("inf")) <= per_night]
        if candidates:
            return sorted(candidates, key=lambda x: (-x.get("rating", 0), x["base_rate_inr"]))[0]
        
        # Fallback: pick the absolute cheapest
        return min(hotels, key=lambda x: x.get("base_rate_inr", float("inf")))

    def get_route_info(self, origin_id: str, dest_id: str, tier: str) -> Dict[str, Any]:
        """Returns travel time, distance, and cost between two points using route map or Haversine fallback."""
        entry = self.route_map.get((origin_id, dest_id)) or self.route_map.get((dest_id, origin_id))
        
        if entry:
            dist = entry.get("distance_km")
            time_min = entry.get("time_min")
            
            if dist is None or time_min is None:
                dist = self._distance_by_ids(origin_id, dest_id)
                time_min = dist / SPEED_KMPH * 60.0
                
            cost_field = f"cost_{tier}"
            cost = entry.get(cost_field)
            if cost is None:
                cost = COST_PER_KM_BY_TIER.get(tier, 18.0) * (dist or 0)
                
            return {"distance_km": dist, "time_hours": (time_min or 0) / 60.0, "cost_inr": cost}
            
        # Complete fallback - use lat/lon to calculate distance/time/cost
        dist = self._distance_by_ids(origin_id, dest_id)
        t_hours = travel_time_hours(dist)
        cost = COST_PER_KM_BY_TIER.get(tier, 18.0) * dist
        return {"distance_km": dist, "time_hours": t_hours, "cost_inr": cost}

    def _distance_by_ids(self, id1: str, id2: str) -> float:
        """Helper to retrieve coordinates from POI, Hotel, or Food ID"""
        def coords_for(identifier: str) -> Optional[Tuple[float, float]]:
            if identifier in self.hotel_by_id:
                h = self.hotel_by_id[identifier]
                return (h.get("latitude"), h.get("longitude"))
            if identifier in self.poi_by_id:
                p = self.poi_by_id[identifier]
                return (p.get("latitude"), p.get("longitude"))
            if identifier in self.food_by_id:
                f = self.food_by_id[identifier]
                return (f.get("latitude"), f.get("longitude"))
            return None

        c1 = coords_for(id1)
        c2 = coords_for(id2)
        if c1 and c2 and all(c is not None for c in c1 + c2):
            return haversine_km(c1, c2)
        return 10.0

    def find_nearest_unvisited_poi(self, current_id: str, unvisited: List[str]) -> Optional[str]:
        """Greedily select the nearest POI from the unvisited list"""
        best, best_dist = None, float("inf")
        for pid in unvisited:
            dist = self._distance_by_ids(current_id, pid)
            if dist < best_dist:
                best_dist = dist
                best = pid
        return best

    def find_food_near(self, lat: float, lon: float, preferred_tier: str) -> Optional[Dict[str, Any]]:
        """Select nearest food place with a price tier <= preferred_tier"""
        tier_order = ["B", "C", "P", "R"]
        allowed = tier_order[: tier_order.index(preferred_tier) + 1] if preferred_tier in tier_order else tier_order
        
        best = None
        best_d = float("inf")
        for f in self.food_by_id.values():
            if f.get("price_tier") not in allowed:
                continue
            d = haversine_km((lat, lon), (f["latitude"], f["longitude"]))
            if d < best_d:
                best, best_d = f, d
        return best

    def plan_trip(self, hotel_id: str, tier: str, days: int, total_budget: float) -> Dict[str, Any]:
        """Main planner logic with day-wise state reset."""
        hotel = self.hotel_by_id[hotel_id]
        nights = max(1, days - 1) if days > 1 else 1
        hotel_cost_total = hotel.get("base_rate_inr", 0) * nights

        remaining_budget = total_budget - hotel_cost_total
        if remaining_budget < 0:
            console.print(f"[red]Warning: Budget too small to afford selected hotel for {nights} nights.[/red]")

        # Budget split (40% Food, 40% Transport/Entry, 20% Buffer)
        per_day_budget = max(0, remaining_budget / days) if days > 0 else remaining_budget
        per_day_food_allow = per_day_budget * 0.4
        per_day_transport_allow = per_day_budget * 0.4
        per_day_entry_allow = per_day_budget * 0.2

        # Manage unvisited POIs globally across the trip
        all_poi_ids = [p["poi_id"] for p in self.data.get(f"{self.city_name.lower()}_poi", [])]
        all_poi_ids_sorted = sorted(all_poi_ids, key=lambda pid: -self.poi_by_id[pid].get("time_hrs", 1.0))
        
        visited_in_trip = set() 
        itinerary_days = []
        
        # --- Start Daily Loop ---
        for day_idx in range(days):
            day_plan = {"day": day_idx + 1, "items": [], "total_time_hr": 0.0, "spent_inr": 0.0}
            time_left = DAILY_ACTIVE_HOURS - FOOD_BUFFER_HOURS
            
            # Daily budget reset
            money_left_food = per_day_food_allow
            money_left_transport = per_day_transport_allow
            money_left_entry = per_day_entry_allow

            # Start each day from hotel
            current_loc_id = hotel_id
            
            # POIs eligible for today
            unvisited_today = [pid for pid in all_poi_ids_sorted if pid not in visited_in_trip]

            attempts = 0
            while time_left > 0.25 and unvisited_today and attempts < 200:
                candidate_id = self.find_nearest_unvisited_poi(current_loc_id, unvisited_today)
                
                if not candidate_id:
                    break
                    
                poi = self.poi_by_id[candidate_id]
                poi_time = poi.get("time_hrs", self.model["global"]["avg_poi_time"])
                poi_fee = poi.get("entry_fee_inr_approx", 0)

                route = self.get_route_info(current_loc_id, candidate_id, tier)
                travel_time = route["time_hours"]
                travel_cost = route["cost_inr"]

                # Check Time Constraint
                if travel_time + poi_time > time_left:
                    break 

                # Check Cost Constraint
                if travel_cost > money_left_transport or poi_fee > money_left_entry:
                    unvisited_today.remove(candidate_id)
                    attempts += 1
                    continue

                # Accept POI for today
                day_plan["items"].append({
                    "from": current_loc_id,
                    "to": candidate_id,
                    "poi": poi,
                    "travel_time_hr": travel_time,
                    "travel_cost_inr": travel_cost,
                    "visit_time_hr": poi_time,
                    "entry_fee_inr": poi_fee
                })
                
                # Update daily budgets and time
                time_left -= (travel_time + poi_time)
                day_plan["total_time_hr"] += (travel_time + poi_time)
                day_plan["spent_inr"] += (travel_cost + poi_fee)
                money_left_transport -= travel_cost
                money_left_entry -= poi_fee

                # Update trip-wide tracking
                current_loc_id = candidate_id
                visited_in_trip.add(candidate_id)
                unvisited_today.remove(candidate_id)
                attempts += 1

            # --- Daily Food Stop ---
            if day_plan["items"]:
                last_poi_id = day_plan["items"][-1]["to"]
                last_coords = (self.poi_by_id[last_poi_id]["latitude"], self.poi_by_id[last_poi_id]["longitude"])
                food_choice = self.find_food_near(last_coords[0], last_coords[1], tier)
                
                if food_choice:
                    food_cost = food_choice.get("price_for_two_inr", 0)
                    per_person = food_cost / 2.0
                    
                    if per_person <= money_left_food:
                        day_plan["items"].append({
                            "from": last_poi_id,
                            "to": f"FOOD::{food_choice['food_id']}",
                            "food": food_choice,
                            "travel_time_hr": 0.1,
                            "travel_cost_inr": 0,
                            "visit_time_hr": FOOD_BUFFER_HOURS,
                            "entry_fee_inr": per_person
                        })
                        day_plan["spent_inr"] += per_person
                        day_plan["total_time_hr"] += (0.1 + FOOD_BUFFER_HOURS) 
                        money_left_food -= per_person

            # --- End of Day: Return to Hotel ---
            if day_plan["items"]:
                back_route = self.get_route_info(current_loc_id, hotel_id, tier)
                day_plan["items"].append({
                    "from": current_loc_id,
                    "to": hotel_id,
                    "travel_time_hr": back_route["time_hours"],
                    "travel_cost_inr": back_route["cost_inr"],
                    "visit_time_hr": 0,
                    "entry_fee_inr": 0
                })
                day_plan["spent_inr"] += back_route["cost_inr"]
                day_plan["total_time_hr"] += back_route["time_hours"]

            itinerary_days.append(day_plan)

        total_spent = hotel_cost_total + sum(d["spent_inr"] for d in itinerary_days)
        
        result = {
            "hotel": hotel,
            "nights": nights,
            "hotel_cost_total": hotel_cost_total,
            "itinerary_days": itinerary_days,
            "total_spent": total_spent,
            "budget": total_budget,
            "remaining_budget": total_budget - total_spent
        }
        return result


# ---------- CLI & flow ----------
def main():
    console.print(Panel("[bold cyan]Multi-City AI Trip Planner[/bold cyan]\n[dim]Choose your city and let AI plan your perfect trip![/dim]"))

    # Load dataset file
    filename = Prompt.ask(f"Dataset filename (json) [{DEFAULT_DATA_FILE}]", default=DEFAULT_DATA_FILE)
    all_data = load_json_file(filename)

    # List available cities
    available_cities = list_available_cities(all_data)
    if not available_cities:
        console.print("[red]No cities found in the dataset![/red]")
        sys.exit(1)

    console.print(f"\n[green]Available cities:[/green] {', '.join(available_cities)}")
    
    # Ask user to choose a city
    city_choice = Prompt.ask(f"Which city do you want to explore?", choices=available_cities)
    
    # Extract city-specific data
    city_data = get_city_data(all_data, city_choice)
    if not city_data:
        console.print(f"[red]Could not find data for {city_choice}[/red]")
        sys.exit(1)

    console.print(f"\n[bold green]Great choice! Planning your trip to {city_choice}[/bold green]")

    # Train / compute stats for selected city
    model_stats = train_from_data(city_data, city_choice)

    # Ask user for trip preferences
    days = IntPrompt.ask("Trip duration in days", default=3)
    budget = Prompt.ask("Total budget (INR) for the trip (example: 15000)", default="15000")
    try:
        budget_val = float(budget)
    except Exception:
        console.print("[red]Invalid budget; using 15000[/red]")
        budget_val = 15000.0

    console.print("Cost tiers are: B (Backpacker), C (Comfort), P (Premium), R (Regal)")
    preferred_tier = Prompt.ask("Preferred price tier (B/C/P/R) or leave blank to auto-choose", default="").strip().upper()
    if preferred_tier not in ("B", "C", "P", "R"):
        preferred_tier = None

    # Build planner for selected city
    planner = OfflineTripPlanner(city_data, model_stats, city_choice)

    # Choose hotel
    nights = max(1, days - 1) if days > 1 else 1
    hotel_choice_obj = planner.pick_hotel_for_budget(budget_val, nights, preferred_tier=preferred_tier)
    console.print(f"[blue]Selected hotel:[/blue] [bold]{hotel_choice_obj['name']}[/bold] (tier {hotel_choice_obj['price_tier']}, rate ₹{hotel_choice_obj['base_rate_inr']}/night)")

    # Plan trip
    itinerary = planner.plan_trip(hotel_choice_obj["hotel_id"], hotel_choice_obj["price_tier"], days, budget_val)

    # Display itinerary
    console.print(Panel(f"[bold]Trip Summary for {city_choice} - {days} days[/bold]\nHotel: {itinerary['hotel']['name']} | Nights: {itinerary['nights']} | Hotel cost: ₹{itinerary['hotel_cost_total']:.2f}\nTotal estimated spent: ₹{itinerary['total_spent']:.2f} | Budget: ₹{itinerary['budget']:.2f} | Remaining: ₹{itinerary['remaining_budget']:.2f}", title="Summary"))

    # Print day-wise structured table
    for day in itinerary["itinerary_days"]:
        table = Table(title=f"Day {day['day']} - Time planned: {day['total_time_hr']:.2f} hrs | Spent: ₹{day['spent_inr']:.2f}")
        table.add_column("No", justify="center")
        table.add_column("From")
        table.add_column("To")
        table.add_column("Activity")
        table.add_column("Time (hrs)", justify="right")
        table.add_column("Cost (₹)", justify="right")

        for idx, itm in enumerate(day["items"], start=1):
            frm = itm.get("from")
            to = itm.get("to")
            activity = ""
            if itm.get("poi"):
                activity = f"Visit: {itm['poi']['name']}"
            elif itm.get("food"):
                activity = f"Eat: {itm['food']['name']} (tier {itm['food']['price_tier']})"
            elif to in planner.hotel_by_id:
                activity = "Return to hotel"
            else:
                activity = "Transit"

            time_hr = itm.get("travel_time_hr", 0) + itm.get("visit_time_hr", 0)
            cost = itm.get("travel_cost_inr", 0) + itm.get("entry_fee_inr", 0)
            table.add_row(str(idx), str(frm), str(to), activity, f"{time_hr:.2f}", f"{cost:.2f}")

        console.print(table)

    # Save summary text
    try:
        with open(SAVE_SUMMARY_FILE, "w", encoding="utf-8") as f:
            f.write(f"Trip Summary for {city_choice} - {days} days\nHotel: {itinerary['hotel']['name']} - Nights: {itinerary['nights']}\n")
            f.write(f"Hotel cost: ₹{itinerary['hotel_cost_total']:.2f}\nEstimated total spent: ₹{itinerary['total_spent']:.2f}\nRemaining: ₹{itinerary['remaining_budget']:.2f}\n\n")
            for day in itinerary["itinerary_days"]:
                f.write(f"Day {day['day']} (Time planned: {day['total_time_hr']:.2f} hrs) (Spent: ₹{day['spent_inr']:.2f})\n")
                for itm in day["items"]:
                    if itm.get("poi"):
                        f.write(f"  Visit {itm['poi']['name']} - visit {itm['visit_time_hr']}h | entry ₹{itm['entry_fee_inr']}\n")
                    elif itm.get("food"):
                        f.write(f"  Eat at {itm['food']['name']} - cost approx ₹{itm['entry_fee_inr']}\n")
                    else:
                        f.write(f"  Transit {itm.get('from')} -> {itm.get('to')} | travel cost ₹{itm.get('travel_cost_inr')}\n")
                f.write("\n")
        console.print(f"[green]Saved trip summary to {SAVE_SUMMARY_FILE}[/green]")
    except Exception as e:
        console.print(f"[red]Failed to save summary: {e}[/red]")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[red]User cancelled.[/red]")
        sys.exit(0)