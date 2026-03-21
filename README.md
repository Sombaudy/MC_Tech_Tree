# Minecraft HRL Tech Tree

Hierarchical reward system for a Minecraft HRL agent. Defines what items exist,
what they require to unlock, how many of each material are needed to craft them,
and what reward fires when the agent first obtains each one.

---

## Files

| File | Purpose |
|---|---|
| `tech_tree.yaml` | Hand-editable source of truth. Edit this directly or via the editor. |
| `tech_tree_editor.html` | Visual drag-and-drop editor. Open in any browser, no server needed. |
| `tech_tree.py` | Validator, exporter, and runtime reward manager. |
| `training_config.json` | Flat JSON consumed by training scripts. Re-export after any YAML change. |

---

## Tier Structure

| Tier | Contents |
|---|---|
| 0 | Raw resources with no prerequisites (wood log) |
| 1 | Basic craftables: planks, sticks |
| 2 | Crafting table |
| 3 | Wooden tools and weapons; basic combat gate |
| 4 | Coal, stone, torch (unlocked by wooden pickaxe) |
| 5 | Furnace, stone tools (unlocked by wooden pickaxe + stone) |
| 6 | Iron ore, iron ingot, smelt gate, mine-iron gate |
| 7 | Iron tools, iron armor, iron combat gates |
| 8 | Mine-diamond gate, raw diamond (hard-gated behind iron pickaxe) |
| 9 | Diamond tools, diamond armor, full-diamond milestone |

---

## Node Types

- **resource** — mined or collected from the world
- **craftable** — produced at a crafting table or furnace
- **station** — crafting table, furnace (one-shot; reward fires once per episode)
- **gate** — capability milestone that fires when prerequisites are met (one-shot)
- **milestone** — major objective (one-shot, large reward)

---

## Prerequisite System

Each node has two independent prerequisite fields:

**`requires`** — binary existence check. The listed nodes must have been obtained
at least once before this node can be unlocked. Used for hard tool gates:

```
iron_ore requires [stone_pickaxe]   # wooden pickaxe drops nothing — hard lock
diamond  requires [iron_pickaxe]    # stone pickaxe drops nothing — hard lock
```

**`quantity_requires`** — inventory count check. The agent must hold at least N
of each listed item before the craft reward fires. Reflects actual Minecraft
recipe costs:

```
iron_pickaxe quantity_requires: {iron_ingot: 3, sticks: 2}
iron_chestplate quantity_requires: {iron_ingot: 8}
nether_portal quantity_requires: {obsidian: 10}
```

Both checks must pass for a node's reward to fire.

---

## Reward Design

Rewards increase with progression depth. Small dense rewards early, large sparse
rewards at capability gates and milestones:

```
wood_log        +0.3    planks          +0.4
crafting_table  +1.0    wooden_pickaxe  +1.0
stone_pickaxe   +1.5    gate_mine_iron  +3.0  ← capability unlock
iron_pickaxe    +3.0    gate_mine_diamond +5.0
diamond_pickaxe +6.0    gate_full_diamond +12.0
```

**One-shot nodes** (stations, gates, milestones) fire their reward exactly once
per episode regardless of how many times the agent re-obtains them.

**Why no tool-tier reward multipliers:** The agent is incentivised to upgrade
tools through the tech tree's own structure — iron pickaxe gives +3.0 and
unlocks a +5.0 gate, creating an +8.0 pull signal. The environment's step cost
(mining iron ore with a stone pickaxe takes ~3× longer) handles the efficiency
incentive without needing reward shaping.

---

## Using the Reward Manager in Training

```python
from tech_tree import TechTreeRewardManager

manager = TechTreeRewardManager.from_yaml()

# --- Episode start ---
manager.reset()

# --- Each time the agent obtains something ---
reward = manager.on_item_obtained("iron_ingot", count=1)

# --- Dense shaping signal (add to env reward each step) ---
shaping = manager.shaping_reward("iron_ingot", count=1)
# Shaping is capped at required quantity — no farming incentive

# --- Mid-level policy: what does the agent still need? ---
still_needed = manager.needed_quantities("iron_pickaxe")
# → {"iron_ingot": 2, "sticks": 2}  (if agent already has 1 ingot)

# --- Sub-goal chain for a target ---
chain = manager.subgoal_chain("iron_pickaxe")
# → ["iron_ore", "iron_ingot", "iron_pickaxe"]  (excluding already-unlocked)
```

---

## Editing the Tree

**Visual editor** — open `tech_tree_editor.html` in a browser:

| Mode | Key | Action |
|---|---|---|
| Select | V | Drag nodes to reposition |
| Edit | E | Click a node to open edit modal |
| Connect | C | Drag from node to node to add a prerequisite edge |
| Delete | D | Click a node or edge to remove it |
| — | N | Add a new node |
| — | Ctrl+Z | Undo last change |
| — | Ctrl+S | Export YAML |

After editing, click **Export YAML** to save `tech_tree.yaml`, then run:

```bash
python tech_tree.py --export training
```

**Direct YAML editing** — edit `tech_tree.yaml` in any text editor, then validate:

```bash
python tech_tree.py                     # validate only
python tech_tree.py --export training   # validate + write training_config.json
python tech_tree.py --export dot        # write Graphviz .dot for external viewers
python tech_tree.py --add               # interactive CLI wizard to add a node
```

---

## Validation Checks

The validator (`tech_tree.py`) catches:

- Duplicate node IDs
- `requires` or `quantity_requires` referencing a non-existent node
- Cycles in the prerequisite graph
- Reward regression between same-type craftable nodes
- Gates or milestones with no prerequisites
- Invalid node type values