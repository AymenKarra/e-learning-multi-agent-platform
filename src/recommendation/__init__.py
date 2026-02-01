"""
Recommendation Module

Contains collaborative filtering and hybrid recommendation components.
"""

from .collaborative_filter import CollaborativeFilter, load_user_ratings

__all__ = ["CollaborativeFilter", "load_user_ratings"]
