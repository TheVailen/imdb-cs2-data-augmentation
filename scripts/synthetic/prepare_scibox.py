"""Convert the original Label Studio exports to portable SciBox import tasks."""
import argparse
import copy
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import quote
from zipfile import ZIP_DEFLATED, ZipFile

PEOPLE = ("andrey", "iskander")
IMAGE_NAME = re.compile(r"CS2-\d+\.jpg")
IMDB_XML = """<View>
  <Text name="review" value="$review"/>
  <Choices name="sentiment" toName="review" choice="single-radio" required="true">
    <Choice value="positive"/>
    <Choice value="negative"/>
    <Choice value="review_required"/>
  </Choices>
</View>
"""
CS2_XML = """<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    <Label value="Counter terrorist" background="#40a9ff"/>
    <Label value="T" background="#fa541c"/>
  </RectangleLabels>
</View>
"""


def annotation(task):
    valid = [entry for entry in task["annotations"] if not entry.get("was_cancelled")]
    if len(valid) != 1:
        raise ValueError(f"Expected one submitted annotation for {task['id']}")
    return valid[0]


def clean_tasks(tasks, person, kind, frame_names, prefix):
    result = {}
    for task in tasks:
        source_data = task["data"]
        entered = annotation(task)
        regions = copy.deepcopy(entered["result"])
        if kind == "cs2":
            name = IMAGE_NAME.search(PurePosixPath(source_data["image"]).name).group()
            assert name in frame_names, name
            source_data = {"image": prefix+quote(name), "filename": name, "item_id":name[:-4]}
            if any(r["from_name"]!="label" or r["to_name"]!="image" for r in regions):
                raise ValueError(f"Unexpected rectangle controls for {name}")
        else:
            source_data = {k:source_data[k] for k in ("item_id","review")}
            for region in regions:
                assert region["type"]=="choices"
                region["from_name"]="sentiment"
                region["to_name"]="review"
        key = source_data["item_id"]
        assert key not in result, key
        result[key] = {"data":source_data, "annotations":[{"result":regions}],
                       "meta":{"source_annotator":person,"source_task_id":task["id"],
                               "source_annotation_id":entered["id"],"lead_time_seconds":entered.get("lead_time")}}
    return [result[key] for key in sorted(result)]


def build(source, destination, prefix):
    if not prefix.endswith("/"):
        raise ValueError("The media prefix must end with /")
    with ZipFile(source) as original, ZipFile(destination, "w", ZIP_DEFLATED) as out:
        with ZipFile(io.BytesIO(original.read("data/cs2_frames.zip"))) as frames:
            names = {n for n in frames.namelist() if IMAGE_NAME.fullmatch(n)}
            assert len(names) == 51
            for name in sorted(names):
                out.writestr("media/cs2/"+name, frames.read(name))
        out.writestr("configs/imdb.xml", IMDB_XML)
        out.writestr("configs/cs2.xml", CS2_XML)
        imdb = {}
        for kind in ("imdb","cs2"):
            for person in PEOPLE:
                raw = json.loads(original.read(f"annotations/labeled_{kind}_by_{person}.json"))
                tasks = clean_tasks(raw, person, kind, names, prefix)
                assert len(tasks)==(50 if kind=="imdb" else 51)
                out.writestr(f"tasks/{kind}_{person}.json",json.dumps(tasks,ensure_ascii=False,indent=2))
                if kind=="imdb":
                    imdb[person] = {t["data"]["item_id"]:(t["data"]["review"],t["annotations"][0]["result"][0]["value"]["choices"][0])
                                    for t in tasks}
        assert imdb["andrey"] == imdb["iskander"]
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["item_id","review","sentiment"])
        writer.writerows((item,*review) for item,review in sorted(imdb["andrey"].items()))
        out.writestr("consensus/imdb_agreed.csv",stream.getvalue())
        out.writestr("source_archive_sha256.txt",hashlib.sha256(source.read_bytes()).hexdigest()+"\n")
    with ZipFile(destination) as check:
        assert check.testzip() is None


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--media-prefix",default="s3://YOUR_BUCKET/coursework/cs2/media/")
    args=parser.parse_args()
    build(args.archive,args.output,args.media_prefix)
