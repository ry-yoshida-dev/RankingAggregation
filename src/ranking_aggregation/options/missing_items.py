from enum import Enum


class MissingItems(Enum):
    """
    Meaning of the items that a ranking leaves out.

    Attributes
    ----------
    BOTTOM
        The ranking is a top-k list: the items it leaves out are tied below every
        item it ranks.
    IGNORED
        The ranking says nothing about the items it leaves out, such as when each
        judge sees only a subset of the items.
    """

    BOTTOM = "bottom"
    IGNORED = "ignored"
