"""Assemble original synthetic movie reviews from model-written scenario fragments.

Usage: python generate_imdb.py OUTPUT_DIRECTORY --original "/path/IMDB Dataset.csv" --manual /path/imdb_label_studio_import.csv
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
import json
from pathlib import Path
import random
import re
import statistics
import unicodedata

SCENARIOS = [
    ("drama", "A daughter has one weekend to clear out her father's repair shop.",
     "The unfinished radio on the workbench gives the two sisters something to do instead of explaining their whole childhood.",
     "The unfinished radio is treated as shorthand for a family history the film never takes the time to show."),
    ("mystery", "A night clerk sees the same stranger check into three different rooms.",
     "I liked how the shift log quietly becomes evidence. A detail that looked like a mistake matters on the second viewing.",
     "The shift log keeps promising a puzzle with rules. Then the last scene invents an exception for nearly every clue."),
    ("comedy", "The members of a neighborhood choir accidentally book a wedding and a funeral for the same afternoon.",
     "The comedy comes from people trying to be polite while an increasingly ridiculous schedule falls apart.",
     "The basic mix-up should have been enough, but the film keeps turning each small problem into the same shouting match."),
    ("science fiction", "A museum guard learns that a display can replay one ordinary hour from a visitor's life.",
     "The film makes a surprisingly small story out of a big idea. It is the things people decide to leave out that got to me.",
     "The device is an interesting idea until the script needs it to work differently every fifteen minutes."),
    ("romance", "Two people who used to share a kitchen reopen it for a single evening after years apart.",
     "The affection shows up in the way they still move around each other without asking. It made the bigger scenes feel earned.",
     "The setup is intimate, but the leads spend most of the evening trading lines that sound written for the trailer."),
    ("thriller", "A ferry dispatcher gets conflicting reports about the passengers on a boat about to dock.",
     "The waiting is unusually tense because each new call narrows the choices instead of just increasing the noise.",
     "There are a lot of urgent phone calls, but they mostly repeat information we already know."),
    ("animation", "An apprentice painter loses a borrowed color just as the town prepares for its winter festival.",
     "The jokes and the visual details work for different ages. A little figure repainting the same sign became my favorite running gag.",
     "Inventing a town where colors can go missing should have led to stranger images than the ones we get."),
    ("documentary", "A small town spends its last summer maintaining a public observatory.",
     "The interviews make space for people to change their minds, especially the volunteer who has to explain what the telescope costs.",
     "The interviews are cut into short fragments, so it is hard to understand the disagreement about who should pay for the observatory."),
    ("adventure", "Three cousins follow a map drawn from memory through a rainy coastal village.",
     "The places feel connected. Getting from the pier to the old greenhouse tells you as much about the cousins as their arguments do.",
     "The village looks appealing, but the journey itself feels like a string of checkpoints somebody needed to cross off."),
    ("horror", "A caretaker hears a rehearsal inside a theater that has been closed for decades.",
     "The sound design lets you sit with a noise for a while before telling you what to fear. A few of those silences stayed with me.",
     "Almost every unsettling moment is followed by a loud sting, which teaches you to stop paying attention to the quieter parts."),
    ("sports drama", "A struggling youth team practices on a court scheduled to close at the end of the month.",
     "The kids come across as teammates with their own opinions, not a row of little speeches about perseverance.",
     "The players are introduced as people and then mostly used to repeat the coach's lesson back to him."),
    ("historical drama", "A newspaper proofreader tries to identify who rewrote an announcement before it went to print.",
     "The quiet disagreements in the printing room make the period feel inhabited. Several characters have good reasons to stay silent.",
     "The printing room is convincingly built, but the characters keep pausing to deliver background information to each other."),
    ("family drama", "A teenager agrees to train a neighbor's stubborn dog over the summer.",
     "The film is patient enough to let a small improvement matter. The dog keeps acting like a dog even in the sentimental bits.",
     "The dog has more personality than most of the people, and the training scenes start to feel like repeats."),
    ("crime drama", "A courier has to return a misdelivered package before the shop it came from closes.",
     "The late-night errands build into a portrait of the neighborhood. Even the people we see once seem to have a life elsewhere.",
     "The errands make for a neat premise, but people seem to enter and leave the story only when the next address is needed."),
    ("fantasy", "A librarian has to reshelve a book that changes its ending every time someone checks it out.",
     "The changing endings give the librarian room to make choices that are funny at first and more painful later.",
     "There is enough material here for a clever short, but the movie keeps adding rules until the original idea almost disappears."),
    ("road movie", "Two siblings drive a borrowed van back to its owner across several towns that are preparing for a storm.",
     "I could tell how long they had known each other from the interruptions alone. The trip felt lived in even in the stretches without much plot.",
     "The changing towns do very little to change the conversation between the siblings. By the third stop I felt like I had seen the whole film."),
    ("indie comedy", "A novice translator is hired to interpret a speech at a festival where nobody has the latest version.",
     "The misunderstandings start out mechanical and get funnier as we learn what each person is trying to protect.",
     "After the first speech goes wrong the same gag is stretched beyond recognition. The audience in the film seemed to have more patience than I did."),
    ("period romance", "Two neighbors recognize each other's handwriting on letters delivered to the wrong house.",
     "The details in the letters matter later, and the pauses between visits feel like part of the relationship.",
     "We spend a great deal of time watching letters arrive without learning anything much about the people writing them."),
]

OPENERS = [
    "I watched this on a weeknight and knew almost nothing about it going in.",
    "A friend mentioned this one in passing, so I finally gave it a shot.",
    "I tend to save movies like this for when I can watch without interruptions.",
    "I came across this while looking for something I hadn't already heard discussed everywhere.",
    "I went into this with no idea how much of the story the description gave away.",
    "I sat down mostly out of curiosity and let it run through to the credits.",
    "I caught this a few days ago. A couple of the smaller moments are what I remember most.",
    "For context, I went in without having seen a trailer.",
    "I picked this largely because its premise sounded simple.",
    "I watched it with someone who came away with a very different opinion.",
    "This was one of the movies I had been putting off for no particular reason.",
    "I had time for one film that evening, and this was the one I picked.",
    "I will keep the ending out of this, since seeing it cold probably helps.",
    "There was very little going on around me when I watched it, which probably made the smaller choices more obvious.",
    "I kept trying to figure out what kind of movie this wanted to be in its first few minutes.",
    "I remember being more curious about the people in the story than about the promise made by the premise.",
    "I put it on without reading any of the other reviews.",
    "I started writing this just after the credits and came back to it the next morning.",
]
POS = [
    "It gives the cast time to react. A scene often gets its point across before anybody says what they are thinking.",
    "I believed the decisions even when they were messy. The people on screen seemed to be responding to one another.",
    "The middle is a lot quieter than the opening suggests, and for me that was where the film really found its feet.",
    "I liked the space the director leaves between important beats. When the story does speed up, I felt the difference.",
    "The places look used rather than decorated. There is always something small in the distant part of the frame that makes the setting feel occupied.",
    "The camera is often in exactly the right place for a reaction, even when the most obvious thing would have been to follow the person speaking.",
    "The best thing about the script is the way it makes a later scene change how you understand an earlier one.",
    "The score is pretty restrained, and the few times it comes forward it seems to belong to what was already happening.",
    "The last stretch is surprisingly patient. It allows things to settle in a way a bigger movie might have been afraid to try.",
    "The lead actor makes room for the supporting cast. A character we meet for barely a scene can still change the temperature of the whole film.",
    "I kept noticing little exchanges that seemed unimportant until I realized how much they had told me about the characters.",
    "The writing gives the characters some dignity even when they get things wrong. That made their choices much easier to care about.",
    "The edits have a beat of their own. It feels as if the director knows when to get out of a scene and when to hold on.",
    "The film trusts the audience to put things together at its own pace. I appreciated being given the chance to make up my mind.",
    "By the end I was thinking about the opening again. It had done more work than I realized on the first pass.",
    "The quieter performances help the more dramatic moments feel proportionate. I didn't feel that anyone was fighting the script just to be heard.",
]
NEG = [
    "It gives the cast hardly any time to react. If a character has an important feeling, somebody usually explains it before we can see it.",
    "The decisions kept pulling me out of the story. People seemed to forget whatever they had learned as soon as the next scene needed a conflict.",
    "The middle stops the movie dead for long stretches. When the story picks up again, it takes several more scenes to find anywhere to go.",
    "Almost every important beat is followed by a little pause that feels like an instruction to react. I had enough of that by the halfway mark.",
    "Every space is dotted with props, but very few of the rooms looked as though someone had ever used them.",
    "I often wished the camera would stay with the person listening. The film keeps cutting back to speakers even when there is nothing to see in their faces.",
    "The script introduces things as if they are important and drops them once a newer complication takes their place.",
    "The score instructs me to feel something before the scene has established who or what I should care about.",
    "The last stretch tries to settle practically everything at once. It feels as if a few earlier scenes must have been left out.",
    "There are capable actors all through the cast, but the supporting characters go quiet until the story needs a line from them.",
    "The conversations go in circles. Several times I was sure I had already heard the particular objection two characters were arguing over.",
    "The writing asks the characters to act foolishly whenever an ordinary conversation would solve the problem too quickly.",
    "The cutting interrupts moments that might have worked with a little breathing room, then lingers on things the film has already made clear.",
    "The movie keeps circling back to explain itself and still leaves the decisions that matter least clear.",
    "By the end I had more questions about how the plot had happened than interest in what it was trying to say.",
    "The most dramatic scenes feel disconnected from the smaller performances. Several turns seem to come from a different film.",
]
POS_CAVEATS = [
    "I could have done with one less detour in the middle.",
    "A couple of the smaller parts feel underwritten.",
    "There are spots where the dialogue is almost too tidy.",
    "I saw one of the reveals coming well before the film got there.",
    "Not every stylistic choice worked for me.",
    "There were a few minutes at the start when I wondered if it would ever get going.",
    "A couple of cuts in the early scenes felt abrupt.",
    "The opening and closing scenes are stronger than everything in between.",
    "The movie is sometimes a bit too fond of its own stillness.",
    "Even the scene I liked least had something worth paying attention to.",
]
NEG_CAVEATS = [
    "There is a brief exchange early on that gave me some hope.",
    "A few of the supporting actors do quite a bit with what they are given.",
    "There are some attractive shots along the way.",
    "I can see why the idea sounded interesting on paper.",
    "At least the film does not make every character likable.",
    "The first few minutes showed more promise than I expected.",
    "One of the quieter scenes comes close to making it work.",
    "I liked the production design in parts.",
    "There is a version of the premise that I would gladly watch.",
    "The ending does at least follow through on one of its ideas.",
]
POS_END = [
    "I would happily watch it again with somebody who had never seen it.",
    "This was time well spent. I would recommend it without much hesitation.",
    "I kept thinking about it later that evening, which is usually a good sign.",
    "I liked it quite a bit, including some things I hadn't expected to enjoy.",
    "It won me over by the end. I would make time for it again.",
    "I was glad I stayed with it, and it is one I have already mentioned to a friend.",
    "For the kind of story it is telling, I think it gets a lot right.",
    "This was an easy recommendation for me after the credits rolled.",
    "The more I let it sit, the more I appreciated what the filmmakers had done.",
    "I am still glad this was the film I chose that night.",
]
NEG_END = [
    "By the end I just wanted to watch something else.",
    "I finished it, but I would not suggest spending an evening on it.",
    "I can't think of much about it I would want to see again.",
    "There were enough good ideas to make the result especially disappointing.",
    "I was mostly relieved to see the credits.",
    "I would pass on this one unless there is some very specific reason you want to see it.",
    "In the end the few strong moments were not enough for me.",
    "I wish I had put the time into a different film.",
    "The longer I thought about it, the less I liked the way it had handled that story.",
    "I kept expecting it to come together, and it never really did.",
]


def normalized(text):
    text = html.unescape(re.sub(r"<[^>]*>", " ", text))
    return " ".join(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).lower()))


def original_catalog(source, manual, output, seed):
    grouped = defaultdict(dict)
    for identifier, row in enumerate(csv.DictReader(source.open(encoding="utf-8-sig")), 1):
        digest = hashlib.sha256(normalized(row["review"]).encode()).hexdigest()
        grouped[digest].setdefault(row["sentiment"], (identifier, row["review"]))
    originals = set(grouped)
    if manual:
        originals.update(hashlib.sha256(normalized(row["review"]).encode()).hexdigest()
                         for row in csv.DictReader(manual.open(encoding="utf-8-sig")))
    usable = defaultdict(list)
    for digest, labels in grouped.items():
        if len(labels)==1:
            label, (row_number, text) = next(iter(labels.items()))
            usable[label].append((row_number, label, text, digest))
    rng = random.Random(seed)
    base = rng.sample(usable["positive"],1500)+rng.sample(usable["negative"],1500)
    rng.shuffle(base)
    with (output/"imdb_real_base_3000.csv").open("w", newline="", encoding="utf-8") as stream:
        w=csv.writer(stream)
        w.writerow(("source_row_1_based","sentiment","review","source_group"))
        w.writerows(base)
    return originals, [len(normalized(row[2]).split()) for row in base]


def generate(output, count, seed, original=None, manual=None):
    assert count % 2 == 0
    output.mkdir(parents=True, exist_ok=True)
    originals, real_lengths = original_catalog(original, manual, output, seed) if original else (set(), [])
    rng = random.Random(seed)
    records = []
    seen = set()
    used_by_case = defaultdict(Counter)
    removed = Counter()
    for index in range(count):
        sentiment = "positive" if index%2==0 else "negative"
        good = sentiment=="positive"
        for _ in range(2000):
            case = rng.randrange(len(SCENARIOS))
            genre, premise, positive, negative = SCENARIOS[case]
            opinion = positive if good else negative
            choices = POS if good else NEG
            fact, second = rng.sample(choices,2)
            caveat = rng.choice(POS_CAVEATS if good else NEG_CAVEATS)
            end = rng.choice(POS_END if good else NEG_END)
            opener = rng.choice(OPENERS)
            segments = rng.choice((
                [opener, premise, opinion, fact, caveat, second, end],
                [premise, opinion, caveat, fact, end],
                [opener, premise, fact, opinion, second, caveat, end],
                [premise, fact, opinion, end],
                [opener, premise, caveat, opinion, fact, end],
                [premise, opinion, fact, second, end],
                [opener, premise, opinion, second, end],
                [premise, opinion, caveat, second, fact, end],
            ))
            # Rate-limit joint reuse of a scenario and commentary to diversify the collection.
            diversity_key=(opinion,tuple(sorted(s for s in segments if s in choices)))
            group=(sentiment, case)
            if used_by_case[group][diversity_key] >= 2:
                removed["repeat_core"] += 1
                continue
            text = " ".join(segments)
            digest=hashlib.sha256(normalized(text).encode()).hexdigest()
            if digest in seen or digest in originals:
                removed["normalized_duplicate"] += 1
                continue
            used_by_case[group][diversity_key]+=1
            seen.add(digest)
            records.append({"item_id":f"IMDB-SYN-{index+1:05d}", "sentiment":sentiment,
                            "review":text, "genre":genre, "source_group":f"fictional-scenario-{case+1:02d}",
                            "method":"llm_authored_fragments_procedural_assembly",
                            "augmentation_of_real":False})
            break
        else:
            raise RuntimeError("Insufficient unique combinations.")
    rng.shuffle(records)
    with (output/"imdb_synthetic.csv").open("w", newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (output/"imdb_review_sample.md").write_text("# IMDb synthetic sample\n\n"+"\n\n".join(
        f"**{r['item_id']} · {r['sentiment']} · {r['genre']}**\n\n{r['review']}" for r in records[:24]
    ),encoding="utf-8")
    lengths=[len(normalized(r["review"]).split()) for r in records]
    summary={
        "accepted":len(records),"augmentation_of_real_count":0,"seed":seed,
        "label_counts":dict(Counter(r["sentiment"] for r in records)),
        "coverage":dict(Counter(r["genre"] for r in records)),
        "scenario_families":len(SCENARIOS),
        "median_synthetic_words":statistics.median(lengths),
        "min_synthetic_words":min(lengths),"max_synthetic_words":max(lengths),
        "median_real_words":statistics.median(real_lengths) if real_lengths else None,
        "normalized_real_and_manual_digests_checked":len(originals),
        "rejected_attempts":dict(removed),
    }
    (output/"imdb_qa.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--original",type=Path)
    parser.add_argument("--manual",type=Path)
    parser.add_argument("--count",type=int,default=3000)
    parser.add_argument("--seed",type=int,default=61301)
    args=parser.parse_args()
    generate(args.output,args.count,args.seed,args.original,args.manual)
