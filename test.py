import json
from collections import Counter

train_link = "./save/Elephant_link_train.json"
test_link = "./save/Elephant_link_test.json"

def load_links(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def get_pc_id(item):
    # format: [[txt_path, txt_idx], [pc_path, pc_idx]]
    return item[1][1]

def check(path, name):
    links = load_links(path)
    pc_counter = Counter(get_pc_id(x) for x in links)

    count_dist = Counter(pc_counter.values())

    print(f"\n[{name}]")
    print("pairs:", len(links))
    print("unique 3D:", len(pc_counter))
    print("caption-count distribution per 3D:")
    for k in sorted(count_dist):
        print(f"  {k} texts per 3D: {count_dist[k]} objects")

check(train_link, "train")
check(test_link, "test")