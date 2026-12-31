from math import log2


def grade(pages, labels, size):
    gold = set(labels)
    if not gold or any(type(i) is not int or not 0 <= i < size for i in gold):
        return None
    if (len(pages) > 5 or len(set(pages)) != len(pages)
            or any(type(i) is not int or not 0 <= i < size for i in pages)):
        raise ValueError("Invalid ranking, reject run")
    hits = [i for i, p in enumerate(pages, 1) if p in gold]
    ideal = sum(1/log2(i+2) for i in range(min(5, len(gold))))
    return dict(outcome=len(hits)/len(gold), complete=int(len(hits) == len(gold)),
                rr=1/hits[0] if hits else 0,
                ndcg=sum(1/log2(i+1) for i in hits)/ideal,
                missing=sorted(gold.difference(pages)))
