"""Curriculum specification and reference video indexing for ASL Learning Path.

Organizes the 100 WLASL signs into progressive thematic levels with signing hints,
and resolves high-quality reference video clips for both standard and custom signs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


CURRICULUM_PATH = Path("data/wlasl100/metadata/curriculum.json")
LABEL_MAP_PATH = Path("data/wlasl100/metadata/label_map.json")
RECORDS_PATH = Path("data/wlasl100/metadata/records.json")
ARCHIVE_DIR = Path("data/wlasl100/processed_archive")
WEB_VIDEOS_DIR = Path("data/wlasl100/web_reference_videos")
CUSTOM_SIGNS_DIR = Path(os.getenv("SIGNSCOPE_DATA_DIR", "data")) / "custom_signs"


LEVEL_DEFINITIONS = [
    {
        "id": "level-1",
        "title": "Level 1: Daily Essentials & Questions",
        "description": "Fundamental conversational words and question markers for everyday exchange.",
        "icon": "💬",
        "words": [
            "yes", "no", "help", "fine", "who", "what", "how", "now",
            "later", "before", "last", "year", "time", "right", "wrong", "same", "but"
        ],
    },
    {
        "id": "level-2",
        "title": "Level 2: Food & Drinks",
        "description": "Common nourishment, fruit, meal, and dining vocabulary.",
        "icon": "🍎",
        "words": [
            "drink", "eat", "apple", "candy", "corn", "fish", "orange",
            "pizza", "cook", "full"
        ],
    },
    {
        "id": "level-3",
        "title": "Level 3: People, Family & Animals",
        "description": "Words for relatives, professions, identity, and domestic animals.",
        "icon": "👥",
        "words": [
            "family", "mother", "man", "woman", "son", "cousin", "doctor",
            "secretary", "deaf", "hearing", "meet", "kiss", "dog", "cow", "bird"
        ],
    },
    {
        "id": "level-4",
        "title": "Level 4: Everyday Objects & Places",
        "description": "Household items, attire, learning venues, and calendar occasions.",
        "icon": "🏠",
        "words": [
            "book", "chair", "table", "bed", "clothes", "shirt", "jacket",
            "hat", "computer", "letter", "paper", "medicine", "city", "school",
            "africa", "thursday", "birthday", "thanksgiving", "graduate"
        ],
    },
    {
        "id": "level-5",
        "title": "Level 5: Colors & Descriptions",
        "description": "Visual hues, physical dimensions, temperature, and quantity descriptors.",
        "icon": "🎨",
        "words": [
            "black", "blue", "brown", "color", "dark", "pink", "purple",
            "white", "cool", "hot", "thin", "tall", "short", "many", "all"
        ],
    },
    {
        "id": "level-6",
        "title": "Level 6: Actions, Verbs & Dynamic Signs",
        "description": "Dynamic verbs, movement signs, and complex two-handed gestures.",
        "icon": "⚡",
        "words": [
            "go", "walk", "dance", "play", "study", "work", "want", "give",
            "tell", "pull", "change", "finish", "forget", "enjoy", "like",
            "can", "decide", "need", "paint", "cheat", "basketball", "bowling",
            "accident", "language"
        ],
    },
]

# Signing tips and kinematic hints for signs
SIGN_HINTS: Dict[str, Dict[str, str]] = {
    # --- Level 1: Daily Essentials & Questions ---
    "yes": {
        "tip": "Make an 'S' fist and nod it forward from the wrist twice like a nodding head.",
        "hand_count": "one",
        "position": "chest/shoulder",
        "motion": "wrist nod down",
    },
    "no": {
        "tip": "Snap your extended index and middle fingers together with your thumb quickly.",
        "hand_count": "one",
        "position": "chest",
        "motion": "quick finger snap",
    },
    "help": {
        "tip": "Place your dominant 'thumbs up' fist on top of your flat non-dominant palm, then lift both together upward.",
        "hand_count": "two",
        "position": "chest rising up",
        "motion": "upward lift",
    },
    "fine": {
        "tip": "Touch the thumb of your open 5-hand with fingers spread against the center of your chest.",
        "hand_count": "one",
        "position": "chest",
        "motion": "thumb tap chest",
    },
    "who": {
        "tip": "Place your thumb tip on your chin and wiggle your extended index finger in and out.",
        "hand_count": "one",
        "position": "chin/mouth",
        "motion": "index wiggle",
    },
    "what": {
        "tip": "Hold both open flat hands facing upward at chest/waist level and shake them gently side to side.",
        "hand_count": "two",
        "position": "waist/chest",
        "motion": "palms up shake",
    },
    "how": {
        "tip": "Place backs of both bent hands together with curled fingers, then roll both hands outward so palms face up.",
        "hand_count": "two",
        "position": "chest",
        "motion": "roll knuckles outward",
    },
    "now": {
        "tip": "Form 'Y' handshapes with both hands (thumb and pinky extended) at chest level, then drop both hands down sharply.",
        "hand_count": "two",
        "position": "chest",
        "motion": "drop downward",
    },
    "later": {
        "tip": "Form an 'L' handshape with your dominant hand, then pivot your index finger downward from the thumb.",
        "hand_count": "one",
        "position": "chest",
        "motion": "thumb pivot forward",
    },
    "before": {
        "tip": "Place your flat dominant palm slightly in front of your shoulder and move it backward over your shoulder.",
        "hand_count": "one",
        "position": "shoulder",
        "motion": "pull backward",
    },
    "last": {
        "tip": "Hold non-dominant pinky finger out horizontally, then strike it downward with your dominant pinky finger.",
        "hand_count": "two",
        "position": "chest",
        "motion": "strike pinky downward",
    },
    "year": {
        "tip": "Form both hands into 'S' fists. Orbit your dominant fist in a circle around your non-dominant fist and land on top.",
        "hand_count": "two",
        "position": "chest",
        "motion": "orbit around fist",
    },
    "time": {
        "tip": "Tap the index finger of your dominant hand twice on the back of your non-dominant wrist like tapping a watch.",
        "hand_count": "two",
        "position": "wrist",
        "motion": "tap wrist twice",
    },
    "right": {
        "tip": "Form index-finger fists on both hands. Bring dominant fist down so pinky edge lands on index finger of base fist.",
        "hand_count": "two",
        "position": "chest",
        "motion": "chop on fist",
    },
    "wrong": {
        "tip": "Form a 'Y' handshape (thumb and pinky out) and firmly tap the middle knuckles against the center of your chin.",
        "hand_count": "one",
        "position": "chin",
        "motion": "tap middle knuckles on chin",
    },
    "same": {
        "tip": "Form a 'Y' handshape with palm facing down, and slide it horizontally side to side between the reference points.",
        "hand_count": "one",
        "position": "chest",
        "motion": "slide side to side",
    },
    "but": {
        "tip": "Cross your extended index fingers in front of your chest, then pull them apart horizontally to the sides.",
        "hand_count": "two",
        "position": "chest",
        "motion": "cross and separate",
    },

    # --- Level 2: Food & Drinks ---
    "drink": {
        "tip": "Form a 'C' handshape as if holding a cup, and tilt it upward toward your mouth.",
        "hand_count": "one",
        "position": "mouth",
        "motion": "tilting toward face",
    },
    "eat": {
        "tip": "Bring your bunched, pinched fingertips (flattened O-shape) repeatedly to touch your lips.",
        "hand_count": "one",
        "position": "mouth/lips",
        "motion": "repeated tap at mouth",
    },
    "apple": {
        "tip": "Form an 'X' handshape with your dominant index knuckle and twist it back and forth against your cheek.",
        "hand_count": "one",
        "position": "cheek",
        "motion": "twist knuckle on cheek",
    },
    "candy": {
        "tip": "Press the tip of your extended index finger against the corner of your jaw or cheek and twist it back and forth.",
        "hand_count": "one",
        "position": "cheek/jaw",
        "motion": "twist index at jaw",
    },
    "corn": {
        "tip": "Hold both hands near your mouth as if grasping an ear of corn, twisting them across your mouth as if biting.",
        "hand_count": "two",
        "position": "mouth",
        "motion": "rotate like cob across mouth",
    },
    "fish": {
        "tip": "Extend flat dominant hand forward with thumb up, waving your hand side to side like a swimming fish.",
        "hand_count": "one",
        "position": "chest/waist",
        "motion": "wiggle forward like swimming",
    },
    "orange": {
        "tip": "Place your hand below your chin in a 'C' shape and squeeze it repeatedly into a fist as if squeezing an orange.",
        "hand_count": "one",
        "position": "chin",
        "motion": "squeeze fist under chin",
    },
    "pizza": {
        "tip": "Form a bent 'V' handshape and trace a double 'Z' pattern in the air in front of your chest or mouth.",
        "hand_count": "one",
        "position": "chest/mouth",
        "motion": "trace Z with double fingers",
    },
    "cook": {
        "tip": "Place dominant flat palm on non-dominant flat palm, flip it over to touch back, and flip again like flipping food in a pan.",
        "hand_count": "two",
        "position": "chest",
        "motion": "flip palm on hand",
    },
    "full": {
        "tip": "Make a fist with non-dominant hand at chest level; sweep flat dominant palm across the top of it toward your chin.",
        "hand_count": "two",
        "position": "chest/chin",
        "motion": "sweep flat hand over fist",
    },

    # --- Level 3: People, Family & Animals ---
    "family": {
        "tip": "Form 'F' handshapes with both hands touching at thumb and index, circle both outward, and bring pinkies together.",
        "hand_count": "two",
        "position": "chest",
        "motion": "horizontal outward circle",
    },
    "mother": {
        "tip": "Place your open dominant thumb against your chin with fingers spread open wide, tapping twice.",
        "hand_count": "one",
        "position": "chin",
        "motion": "tap thumb on chin",
    },
    "man": {
        "tip": "Touch open dominant thumb to forehead, then bring it down to touch the center of your chest.",
        "hand_count": "one",
        "position": "forehead to chest",
        "motion": "touch forehead and lower to chest",
    },
    "woman": {
        "tip": "Touch open dominant thumb to chin, then bring it down to touch the center of your chest.",
        "hand_count": "one",
        "position": "chin to chest",
        "motion": "touch chin and lower to chest",
    },
    "son": {
        "tip": "Salute from your forehead (boy sign), then bring both arms down in front of you into a baby cradling gesture.",
        "hand_count": "two",
        "position": "forehead to chest",
        "motion": "salute and cradle arms",
    },
    "cousin": {
        "tip": "Form a 'C' handshape and shake it gently near your temple (male cousin) or near your jaw (female cousin).",
        "hand_count": "one",
        "position": "temple/jaw",
        "motion": "shake C hand",
    },
    "doctor": {
        "tip": "Form an 'M' or bent-finger handshape and tap fingertips twice on the inside of non-dominant wrist like checking a pulse.",
        "hand_count": "two",
        "position": "wrist",
        "motion": "tap bent fingers on wrist",
    },
    "secretary": {
        "tip": "Bring dominant index/thumb from ear or mouth down across flat non-dominant palm as if writing notes.",
        "hand_count": "two",
        "position": "mouth to palm",
        "motion": "lick pencil and write on palm",
    },
    "deaf": {
        "tip": "Touch dominant index fingertip near your ear, then arc it down to touch near the corner of your mouth.",
        "hand_count": "one",
        "position": "ear to mouth",
        "motion": "touch ear then mouth",
    },
    "hearing": {
        "tip": "Hold dominant index finger horizontally in front of your mouth and roll it in small forward circles.",
        "hand_count": "one",
        "position": "mouth",
        "motion": "small circular roll forward",
    },
    "meet": {
        "tip": "Hold both index fingers pointing upward with knuckles facing each other; bring both hands together until knuckles meet.",
        "hand_count": "two",
        "position": "chest",
        "motion": "bring index fingers together",
    },
    "kiss": {
        "tip": "Bring pinched fingertips of both hands together to meet at your lips, then pull them slightly apart.",
        "hand_count": "two",
        "position": "mouth",
        "motion": "touch fingertips at lips",
    },
    "dog": {
        "tip": "Pat your dominant thigh or snap your middle finger off your thumb twice as if calling a dog.",
        "hand_count": "one",
        "position": "waist/thigh",
        "motion": "pat thigh or snap fingers",
    },
    "cow": {
        "tip": "Place the thumb of your 'Y' handshape against your temple and twist it upward twice like a cow's horn.",
        "hand_count": "one",
        "position": "temple",
        "motion": "twist Y hand upward",
    },
    "bird": {
        "tip": "Place the back of your index finger and thumb at your mouth and open and close them twice like a bird's beak.",
        "hand_count": "one",
        "position": "mouth",
        "motion": "open and close beak",
    },

    # --- Level 4: Everyday Objects & Places ---
    "book": {
        "tip": "Put both flat palms together facing inward, then open them like opening a book, keeping pinkies joined.",
        "hand_count": "two",
        "position": "chest",
        "motion": "palms open outward",
    },
    "chair": {
        "tip": "Curve index and middle fingers of both hands, tapping dominant curved fingers downward twice on base curved fingers.",
        "hand_count": "two",
        "position": "chest",
        "motion": "tap curved fingers down twice",
    },
    "table": {
        "tip": "Cross your dominant forearm over your non-dominant forearm horizontally and tap downward twice.",
        "hand_count": "two",
        "position": "chest",
        "motion": "tap forearms together twice",
    },
    "bed": {
        "tip": "Place flat dominant palm against your tilted cheek and lean your head slightly as if resting on a pillow.",
        "hand_count": "one",
        "position": "cheek",
        "motion": "rest head on flat palm",
    },
    "clothes": {
        "tip": "Use both open hands with thumbs pointing back to brush your chest downward twice with your fingertips.",
        "hand_count": "two",
        "position": "chest",
        "motion": "downward brush twice",
    },
    "shirt": {
        "tip": "Use dominant thumb and index finger to gently pinch the fabric of your shirt near your chest/shoulder twice.",
        "hand_count": "one",
        "position": "chest/shoulder",
        "motion": "pinch fabric twice",
    },
    "jacket": {
        "tip": "Form both hands into 'Y' or loose fists near your shoulders and pull them together inward as if pulling on lapels.",
        "hand_count": "two",
        "position": "shoulders to chest",
        "motion": "pull lapels inward",
    },
    "hat": {
        "tip": "Use dominant open palm or cupped hand to gently tap the crown of your head twice as if touching a hat brim.",
        "hand_count": "one",
        "position": "head",
        "motion": "tap crown of head twice",
    },
    "computer": {
        "tip": "Form a 'C' handshape with dominant hand and sweep it in small arcs along your non-dominant forearm.",
        "hand_count": "two",
        "position": "forearm",
        "motion": "circular arc along arm",
    },
    "letter": {
        "tip": "Touch dominant thumb to your lips, then press the thumb down onto the upright thumb of non-dominant fist.",
        "hand_count": "two",
        "position": "mouth to fist",
        "motion": "lick stamp and press on thumb",
    },
    "paper": {
        "tip": "Hold non-dominant palm flat facing up; brush heel of dominant flat palm backward across it twice.",
        "hand_count": "two",
        "position": "chest",
        "motion": "brush palms backward twice",
    },
    "medicine": {
        "tip": "Place dominant bent middle finger into center of open non-dominant palm and twist it side to side like crushing a pill.",
        "hand_count": "two",
        "position": "chest",
        "motion": "grind middle finger on palm",
    },
    "city": {
        "tip": "Touch fingertips of both open flat hands together like a roof, separate, and tap again slightly shifted.",
        "hand_count": "two",
        "position": "chest",
        "motion": "tap fingertips and twist",
    },
    "school": {
        "tip": "Clap your dominant flat palm downward onto your non-dominant flat palm twice horizontally.",
        "hand_count": "two",
        "position": "chest",
        "motion": "horizontal downward clap",
    },
    "africa": {
        "tip": "Hold open hand in front of face, moving downward in a curve while closing fingers into an 'O' shape.",
        "hand_count": "one",
        "position": "face",
        "motion": "outline continent downward",
    },
    "thursday": {
        "tip": "Form an 'H' handshape (index and middle fingers extended) and rotate it in a small clockwise circle at chest level.",
        "hand_count": "one",
        "position": "chest",
        "motion": "circle H handshape",
    },
    "birthday": {
        "tip": "Touch dominant bent middle finger to your chin, then move down to touch the center of your chest.",
        "hand_count": "one",
        "position": "chin to chest",
        "motion": "middle finger tap chin then chest",
    },
    "thanksgiving": {
        "tip": "Touch fingertips of both open flat hands to your chin, then arc them forward and outward generously toward viewer.",
        "hand_count": "two",
        "position": "mouth to chest",
        "motion": "double hand arc outward",
    },
    "graduate": {
        "tip": "Form a 'G' handshape with dominant hand, spin it in an arc above flat non-dominant palm, and firmly land down.",
        "hand_count": "two",
        "position": "chest",
        "motion": "roll G onto flat palm",
    },

    # --- Level 5: Colors & Descriptions ---
    "black": {
        "tip": "Draw the side of your extended dominant index finger straight across your forehead above your eyebrows from left to right.",
        "hand_count": "one",
        "position": "forehead",
        "motion": "swipe index across brow",
    },
    "blue": {
        "tip": "Form a flat 'B' handshape (four fingers upright, thumb tucked) and twist your wrist side to side repeatedly.",
        "hand_count": "one",
        "position": "chest",
        "motion": "shake B handshape",
    },
    "brown": {
        "tip": "Form a flat 'B' handshape and stroke the side of your index finger down the side of your cheek.",
        "hand_count": "one",
        "position": "cheek",
        "motion": "slide B down cheek",
    },
    "color": {
        "tip": "Hold open 5-hand in front of your chin with palm facing you and flutter your fingertips against your chin.",
        "hand_count": "one",
        "position": "chin",
        "motion": "flutter fingertips on chin",
    },
    "dark": {
        "tip": "Hold both open flat hands up beside your eyes and cross them downward in front of your face, eclipsing the light.",
        "hand_count": "two",
        "position": "eyes to chest",
        "motion": "cross open palms down over eyes",
    },
    "pink": {
        "tip": "Form a 'P' handshape and stroke the tip of your extended middle finger down across your lower lip twice.",
        "hand_count": "one",
        "position": "chin/lips",
        "motion": "stroke middle finger down lips",
    },
    "purple": {
        "tip": "Form a 'P' handshape (index forward, middle down, thumb between) and shake your wrist side to side.",
        "hand_count": "one",
        "position": "chest",
        "motion": "shake P handshape",
    },
    "white": {
        "tip": "Place open palm flat on chest, then pull your hand straight out while closing your fingers into an 'O' bunch.",
        "hand_count": "one",
        "position": "chest",
        "motion": "pull fingers out into bunch",
    },
    "cool": {
        "tip": "Hold both open hands near your chest with bent thumbs and gently fan your fingers toward your face like a breeze.",
        "hand_count": "two",
        "position": "chest",
        "motion": "fan open hands toward face",
    },
    "hot": {
        "tip": "Form a claw hand at your mouth as if removing hot food, and twist your wrist quickly outward and downward.",
        "hand_count": "one",
        "position": "mouth",
        "motion": "throw claw away from mouth",
    },
    "thin": {
        "tip": "Touch tips of both extended pinky fingers together at chest level, then pull them vertically apart with pursed lips.",
        "hand_count": "two",
        "position": "chest",
        "motion": "pull pinkies apart vertically",
    },
    "tall": {
        "tip": "Hold flat non-dominant hand vertically; slide dominant index finger straight upward past its fingertips.",
        "hand_count": "two",
        "position": "chest to head",
        "motion": "slide index upward along palm",
    },
    "short": {
        "tip": "Hold dominant flat palm facing down at waist level and gently bounce it downward twice to indicate low height.",
        "hand_count": "one",
        "position": "waist",
        "motion": "press flat palm downward",
    },
    "many": {
        "tip": "Hold both hands in 'S' fists at chest level with palms up, then flick all fingers open wide into 5-hands while rising.",
        "hand_count": "two",
        "position": "chest",
        "motion": "flick open from fists upward",
    },
    "all": {
        "tip": "Start with flat non-dominant palm facing chest; circle your dominant flat hand out and around to tuck into the palm.",
        "hand_count": "two",
        "position": "chest",
        "motion": "circle dominant hand into base palm",
    },

    # --- Level 6: Actions, Verbs & Dynamic Signs ---
    "go": {
        "tip": "Hold both index fingers pointing upward at chest level, then pivot your wrists forward so both point away from you.",
        "hand_count": "two",
        "position": "chest",
        "motion": "roll index fingers forward",
    },
    "walk": {
        "tip": "Hold both flat hands facing down at waist level and alternate tilting them forward and back like walking feet.",
        "hand_count": "two",
        "position": "waist",
        "motion": "step flat palms back and forth",
    },
    "dance": {
        "tip": "Hold non-dominant palm flat facing up; swing the inverted 'V' fingers of your dominant hand side to side above it.",
        "hand_count": "two",
        "position": "chest",
        "motion": "swing upside-down V fingers",
    },
    "play": {
        "tip": "Form 'Y' handshapes with both hands at chest level and shake your wrists back and forth playfully.",
        "hand_count": "two",
        "position": "chest",
        "motion": "shake Y hands",
    },
    "study": {
        "tip": "Hold non-dominant palm flat facing you; aim the fingertips of your dominant hand at it and flutter fingers rapidly.",
        "hand_count": "two",
        "position": "chest",
        "motion": "flutter fingertips toward palm",
    },
    "work": {
        "tip": "Form both hands into 'S' fists with palms down; tap the base of dominant wrist onto the back of base wrist twice.",
        "hand_count": "two",
        "position": "chest",
        "motion": "tap dominant fist on base fist",
    },
    "want": {
        "tip": "Hold both hands forward with palms facing up and fingers curved into claws, pulling them back toward your chest.",
        "hand_count": "two",
        "position": "chest",
        "motion": "pull claw hands toward body",
    },
    "give": {
        "tip": "Hold both hands with fingers bunched together (flat O-shapes) near chest, pushing them forward while opening slightly.",
        "hand_count": "two",
        "position": "chest",
        "motion": "push flattened O hands forward",
    },
    "tell": {
        "tip": "Touch extended dominant index finger to your chin and flick it straight forward toward the listener.",
        "hand_count": "one",
        "position": "chin",
        "motion": "index finger arcs forward from chin",
    },
    "pull": {
        "tip": "Hold both hands forward as if gripping a rope and pull them back firmly toward your body.",
        "hand_count": "two",
        "position": "chest",
        "motion": "grab and pull toward chest",
    },
    "change": {
        "tip": "Cross both 'X' closed fists at the wrists, then twist your wrists so the bottom hand ends up on top.",
        "hand_count": "two",
        "position": "chest",
        "motion": "cross fists and twist positions",
    },
    "finish": {
        "tip": "Hold both open 5-hands facing your chest, then snap wrists quickly outward so palms face down and out.",
        "hand_count": "two",
        "position": "chest",
        "motion": "flick open hands outward",
    },
    "forget": {
        "tip": "Place fingertips of open flat hand on forehead, then wipe across to the side while closing into an 'A' fist.",
        "hand_count": "one",
        "position": "forehead",
        "motion": "wipe hand across forehead into fist",
    },
    "enjoy": {
        "tip": "Place dominant hand flat on chest and non-dominant hand on belly; rub both in simultaneous circular motions.",
        "hand_count": "two",
        "position": "chest/belly",
        "motion": "circle flat hands on chest and belly",
    },
    "like": {
        "tip": "Place open thumb and middle finger on chest, then pull hand forward while pinching thumb and middle finger together.",
        "hand_count": "one",
        "position": "chest",
        "motion": "pull thumb and middle finger together",
    },
    "can": {
        "tip": "Hold both 'S' fists in front of your chest and drop them downward firmly together with an affirmative nod.",
        "hand_count": "two",
        "position": "chest",
        "motion": "drop S fists downward",
    },
    "decide": {
        "tip": "Touch dominant index finger to your temple, then bring both hands down into 'F' handshapes at chest level firmly.",
        "hand_count": "two",
        "position": "temple to chest",
        "motion": "touch temple then drop F hands",
    },
    "need": {
        "tip": "Form an 'X' handshape with your dominant index finger bent like a hook, and flex your wrist downward firmly.",
        "hand_count": "one",
        "position": "chest",
        "motion": "bend X index downward",
    },
    "paint": {
        "tip": "Hold non-dominant flat palm as a canvas; brush the fingertips of your flat dominant hand up and down across it.",
        "hand_count": "two",
        "position": "chest",
        "motion": "brush dominant fingers up and down",
    },
    "cheat": {
        "tip": "Hold non-dominant arm across chest; strike the crook of your elbow with your dominant hand or slide along it.",
        "hand_count": "two",
        "position": "elbow/arm",
        "motion": "slide dominant hand along arm",
    },
    "basketball": {
        "tip": "Hold both hands curved as if holding a basketball and flick your wrists upward twice like taking a shot.",
        "hand_count": "two",
        "position": "chest/face",
        "motion": "flick wrists upward twice",
    },
    "bowling": {
        "tip": "Form a three-finger grip (thumb, index, middle) and swing your arm forward from behind your hip like rolling a ball.",
        "hand_count": "one",
        "position": "waist/hip",
        "motion": "swing arm forward like rolling ball",
    },
    "accident": {
        "tip": "Hold both open hands apart at chest level, then bring them quickly together so knuckles clash in the middle.",
        "hand_count": "two",
        "position": "chest",
        "motion": "clash fists together in center",
    },
    "language": {
        "tip": "Form 'L' handshapes with both hands touching at thumbs, then twist and wiggle them outward to opposite sides.",
        "hand_count": "two",
        "position": "chest",
        "motion": "wiggle L hands apart horizontally",
    },
}


def build_curriculum(save: bool = True) -> Dict[str, Any]:
    """Scan archive and metadata to generate comprehensive curriculum JSON."""
    records_by_gloss: Dict[str, List[Dict[str, Any]]] = {}
    if RECORDS_PATH.exists():
        with open(RECORDS_PATH) as f:
            records = json.load(f)
        for r in records:
            vid = r.get("video_id")
            if vid and (ARCHIVE_DIR / f"{vid}.mp4").exists():
                records_by_gloss.setdefault(r["gloss"], []).append(r)

    # Sort candidates by preference: signschool/asl5200 > others, reasonable length
    best_video_by_gloss: Dict[str, str] = {}
    for gloss, items in records_by_gloss.items():
        # Prefer signschool or asl5200 sources if available
        def _score(item):
            src = str(item.get("source", "")).lower()
            src_score = 10 if "signschool" in src else (8 if "asl" in src else 5)
            split_score = 3 if item.get("split") == "train" else (2 if item.get("split") == "val" else 1)
            return src_score + split_score

        best = max(items, key=_score)
        best_video_by_gloss[gloss] = best["video_id"]

    processed_levels = []
    total_words = 0

    for lvl in LEVEL_DEFINITIONS:
        words_data = []
        for word in lvl["words"]:
            vid_id = best_video_by_gloss.get(word, "")
            hint = SIGN_HINTS.get(word, {
                "tip": f"Perform the natural sign for '{word}'. Keep hand shapes distinct and within frame.",
                "hand_count": "one_or_two",
                "position": "chest/face",
                "motion": "clear gesture",
            })
            words_data.append({
                "gloss": word,
                "video_id": vid_id,
                "video_url": f"/api/v1/learn/reference/{word}",
                "tip": hint.get("tip"),
                "hand_count": hint.get("hand_count"),
                "position": hint.get("position"),
                "motion": hint.get("motion"),
                "is_custom": False,
            })
            total_words += 1

        processed_levels.append({
            "id": lvl["id"],
            "title": lvl["title"],
            "description": lvl["description"],
            "icon": lvl["icon"],
            "words": words_data,
        })

    curriculum = {
        "total_levels": len(processed_levels),
        "total_words": total_words,
        "levels": processed_levels,
    }

    if save:
        CURRICULUM_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CURRICULUM_PATH, "w") as f:
            json.dump(curriculum, f, indent=2)

    return curriculum


def get_curriculum(include_custom: bool = True) -> Dict[str, Any]:
    """Return cached curriculum or build it, appending custom signs as an active level."""
    if not CURRICULUM_PATH.exists():
        data = build_curriculum(save=True)
    else:
        with open(CURRICULUM_PATH) as f:
            data = json.load(f)

    if include_custom and CUSTOM_SIGNS_DIR.exists():
        custom_words = []
        for sign_dir in sorted(CUSTOM_SIGNS_DIR.iterdir()):
            if not sign_dir.is_dir() or sign_dir.name.startswith("."):
                continue
            sign_name = sign_dir.name
            # Look for video clips
            clips = sorted(list(sign_dir.glob("*.webm")) + list(sign_dir.glob("*.mp4")))
            if clips:
                custom_words.append({
                    "gloss": sign_name,
                    "video_id": clips[0].stem,
                    "video_url": f"/api/v1/learn/reference/{sign_name}?custom=true",
                    "tip": f"User-created custom sign '{sign_name}'. Matches your recorded demonstration.",
                    "hand_count": "dynamic",
                    "position": "custom",
                    "motion": "custom motion",
                    "is_custom": True,
                })

        if custom_words:
            custom_level = {
                "id": "level-custom",
                "title": "Level 7: 🌟 My Custom Signs",
                "description": "Your own recorded and trained custom sign library.",
                "icon": "✨",
                "words": custom_words,
            }
            # Deep copy to avoid mutating cache
            res = {
                "total_levels": data["total_levels"] + 1,
                "total_words": data["total_words"] + len(custom_words),
                "levels": list(data["levels"]) + [custom_level],
            }
            return res

    return data


def resolve_reference_video(gloss: str, is_custom: bool = False) -> Optional[Path]:
    """Resolve file path to the reference video for a standard or custom sign."""
    clean_gloss = gloss.lower().strip()
    if is_custom or (CUSTOM_SIGNS_DIR / clean_gloss).is_dir():
        custom_dir = CUSTOM_SIGNS_DIR / clean_gloss
        if custom_dir.is_dir():
            clips = sorted(list(custom_dir.glob("*.webm")) + list(custom_dir.glob("*.mp4")))
            if clips:
                return clips[0]

    # 1. Prefer web-compatible H.264 video
    web_clip = WEB_VIDEOS_DIR / f"{clean_gloss}.mp4"
    if web_clip.is_file():
        return web_clip

    # 2. Standard WLASL sign fallback to processed_archive
    curriculum = get_curriculum(include_custom=False)
    for lvl in curriculum.get("levels", []):
        for w in lvl.get("words", []):
            if w["gloss"].lower() == clean_gloss:
                vid_id = w.get("video_id")
                if vid_id:
                    candidate = ARCHIVE_DIR / f"{vid_id}.mp4"
                    if candidate.exists():
                        return candidate

    # Fallback to direct search in records.json
    if RECORDS_PATH.exists():
        with open(RECORDS_PATH) as f:
            records = json.load(f)
        for r in records:
            if r.get("gloss", "").lower() == gloss.lower():
                vid = r.get("video_id")
                candidate = ARCHIVE_DIR / f"{vid}.mp4"
                if candidate.exists():
                    return candidate

    return None


if __name__ == "__main__":
    curr = build_curriculum(save=True)
    print(f"Successfully generated curriculum with {curr['total_words']} words across {curr['total_levels']} levels.")
