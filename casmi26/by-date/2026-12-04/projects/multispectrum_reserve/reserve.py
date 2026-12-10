def reserve(anchor, challenger):
    """Protect the first 20 ranks and admit at most three challenger-only structures."""
    if not anchor:
        return list(challenger[:25])
    additions = [key for key in dict.fromkeys(challenger) if key not in set(anchor)][:3]
    return list(dict.fromkeys([*anchor[:20], *additions, *anchor[20:]]))[:25]
