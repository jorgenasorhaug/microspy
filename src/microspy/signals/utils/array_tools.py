#
# Copyright 2026 the microspy developer(s)
#
# This file is part of microspy.
#
# microspy is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# microspy is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with microspy. If not, see <http://www.gnu.org/licenses/>.
#

import numpy as np
from microspy.misc import exceptions

allowed_hor_dirs = ("l2r", "r2l")
allowed_vert_dirs = ("t2b", "b2t")

def depad_arrays(
    arr : np.ndarray,
    **kwargs
) -> list[np.ndarray, ...]:
    """Depad 3 dimensional arrays and return a list of depadded arrays.

    Parameters
    ----------
    arr
        Array to depad.
    kwargs
        keyword argument passed on to :func:'depad_array'.

    Returns
    -------
    depadded
        List of depadded arrays.
    """

    ndim = np.ndim(arr)
    
    if ndim < 2 or ndim > 3:
        raise AttributeError(f"Array of dimension {ndim} "
                "is not supported.")
    depadded = []
    for a in arr:
        depadded.append(
            depad_array(a, **kwargs)
        )
    return depadded   

def depad_array(
    arr : np.ndarray,
    **kwargs
) -> np.ndarray:
    """Depad 2-dimensional array.

    Parameters
    ----------
    arr
        Array to depad.
    kwargs
        empty edges properties; The function looks for 'empty_value' keyword
        to pass on to :func:'_crop_away_empty_edges'. 

    Returns
    -------
    depadded
        Depadded array.
    """
    ndim = np.ndim(arr)
    
    if ndim != 2:
        raise AttributeError(f"Array of dimension {ndim} "
                             "is not supported.")
    
    empty_val = kwargs.get("empty_value")
    if empty_val is None:
        empty_val = 0.0
    
    return _crop_away_empty_edges(arr = arr, empty_value = empty_val)

def _crop_away_empty_edges(
    arr : np.ndarray,
    empty_value : int | float = 0.0
) -> np.ndarray:
    """Crop away empty edges from an array.
    
    Parameters
    ----------
    arr
        Array to remove empty edges from.
    empty_value 
        Value considered empty and will be removed from the returned array.
    
    Returns
    -------
    arr
        Array with empty edges removed    
    """
    # Identify the not-padded area
    y0, x0 = np.where(arr > empty_value)
    
    if len(y0) > 0: 
        y00,y01 = y0.min(), y0.max()+1
        arr = arr[y00:y01,:]
        
    if len(x0) > 0: 
        x00,x01 = x0.min(), x0.max()+1
        arr = arr[:,x00:x01]
    
    return arr
    
import numpy as np


def _parse_flip_axes(
    flip_axis: int | tuple | list | str | None
) -> tuple[int, ...]:
    """Convert flip_axis into a tuple of valid navigation axes."""

    directions = {
        "l2r": (),
        "r2l": (1,),
        "t2b": (),
        "b2t": (0,),
    }

    if flip_axis is None:
        return ()

    if isinstance(flip_axis, str):
        if flip_axis not in directions:
            raise ValueError(
                f"Unsupported flip direction: {flip_axis!r}."
            )
        return directions[flip_axis]

    if isinstance(flip_axis, (int, np.integer)) and not isinstance(
        flip_axis, (bool, np.bool_)
    ):
        flip_axes = (int(flip_axis),)

    elif isinstance(flip_axis, (tuple, list)):
        flip_axes = tuple(flip_axis)

    else:
        raise TypeError(
            "flip_axis must be an integer, tuple, list, string, or None."
        )

    for axis in flip_axes:
        if (
            not isinstance(axis, (int, np.integer))
            or isinstance(axis, (bool, np.bool_))
        ):
            raise TypeError(
                f"Flip axis must be an integer, got {axis!r}."
            )

        if axis not in (0, 1):
            raise ValueError(
                f"Unsupported flip axis {axis}. "
                "Only navigation axes 0 and 1 are allowed."
            )

    return tuple(int(axis) for axis in flip_axes)
    
def _3Darray_2_4Darray(
    arr: np.ndarray,
    to_shape: list | tuple,
    flip_axis: int | tuple | list | str | None = None,
) -> np.ndarray:
    """
    Reshape a 3D image stack into a 4D navigation grid.

    Parameters
    ----------
    arr : np.ndarray
        Image stack with shape (N, H, W).
    to_shape : list | tuple
        Navigation shape (Y, X).
    flip_axis : int | tuple | list | str | None
        Navigation axes to flip.

        0 or "b2t": Flip vertically.
        1 or "r2l": Flip horizontally.
        "l2r" or "t2b": No flipping.
        tuple/list: Flip specified axes sequentially.
        None: No flipping.

    Returns
    -------
    np.ndarray
        Reshaped array with shape (Y, X, H, W).

    Examples
    --------
    >>> arr = np.arange(6 * 16).reshape(6, 4, 4)
    >>> grid = _3Darray_2_4Darray(arr, (2, 3))
    >>> grid.shape
    (2, 3, 4, 4)
    """

    arr = np.asarray(arr)

    if arr.ndim != 3:
        raise ValueError(
            f"Expected a 3D array, got {arr.ndim} dimensions."
        )

    if not isinstance(to_shape, (tuple, list)) or len(to_shape) != 2:
        raise ValueError(
            "to_shape must be a tuple or list containing "
            "exactly two dimensions."
        )

    if any(
        not isinstance(dim, (int, np.integer))
        or isinstance(dim, (bool, np.bool_))
        or dim <= 0
        for dim in to_shape
    ):
        raise ValueError(
            "Navigation dimensions must be positive integers."
        )

    Y, X = map(int, to_shape)
    N, H, W = arr.shape

    if N != Y * X:
        raise ValueError(
            f"Cannot reshape {N} images into "
            f"navigation shape ({Y}, {X})."
        )

    flip_axes = _parse_flip_axes(flip_axis)

    # Reshape image stack into navigation grid.
    grid = arr.reshape(Y, X, H, W)

    # Flip navigation axes.
    for axis in flip_axes:
        grid = np.flip(grid, axis=axis)

    return grid
    
def _4Darray_2_3Darray(
    arr: np.ndarray,
    flip_axis: int | tuple | list | str | None = None,
) -> np.ndarray:
    """
    Reshape a 4D navigation grid into a 3D image stack.

    Parameters
    ----------
    arr : np.ndarray
        Image grid with shape (Y, X, H, W).
    flip_axis : int | tuple | list | str | None
        Navigation axes to flip.

        0 or "b2t": Flip vertically.
        1 or "r2l": Flip horizontally.
        "l2r" or "t2b": No flipping.
        tuple/list: Flip specified axes sequentially.
        None: No flipping.

    Returns
    -------
    np.ndarray
        Reshaped array with shape (Y*X, H, W).

    Examples
    --------
    >>> grid = np.arange(6 * 16).reshape(2, 3, 4, 4)
    >>> stack = _4Darray_2_3Darray(grid)
    >>> stack.shape
    (6, 4, 4)
    """

    arr = np.asarray(arr)

    if arr.ndim != 4:
        raise ValueError(
            f"Expected a 4D array, got {arr.ndim} dimensions."
        )

    Y, X, H, W = arr.shape

    flip_axes = _parse_flip_axes(flip_axis)

    # Flip navigation axes.
    degrid = arr

    for axis in reversed(flip_axes):
        degrid = np.flip(degrid, axis=axis)

    # Reshape navigation grid into image stack.
    return degrid.reshape(Y * X, H, W)