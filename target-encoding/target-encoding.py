def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target.
    """
    if len(categories) != len(targets):
        raise ValueError("Length mismatch between categories and targets")
    if not categories:
        return []

    stats = {}
    for cat, val in zip(categories, targets):
        total, count = stats.get(cat, (0.0, 0))
        stats[cat] = (total + float(val), count + 1)

    means = {cat: total / count for cat, (total, count) in stats.items()}
    return [means[cat] for cat in categories]