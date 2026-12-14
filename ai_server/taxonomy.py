LABELS = {
    "battery": "Pin",
    "cardboard": "Bìa carton",
    "glass": "Thủy tinh",
    "metal": "Kim loại",
    "paper": "Giấy",
    "plastic": "Nhựa",
    "other": "Rác khác",
}

SOURCE_LABELS = {name: name for name in LABELS}
SOURCE_LABELS.update(dict.fromkeys(["trash", "clothes", "shoes", "biological"], "other"))
