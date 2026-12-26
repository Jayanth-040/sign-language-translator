def get_features(hand, width, height):
    wrist = hand[0]
    values = []
    for p in hand:
        values.append((p.x - wrist.x) * width)
        values.append((p.y - wrist.y) * height)
    biggest = max(abs(v) for v in values) or 1
    return [v / biggest for v in values]