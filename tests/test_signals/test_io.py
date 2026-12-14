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
import pytest

import microspy as ms

class TestIO:
    def test_load_unsupported_extension(self, microspy_h5_path):
        #s = ms.load(microspy_h5_path / "pa.h5")
        file_path = microspy_h5_path / "supported.h5"
        #s.save(file_path)
        new_file_path = microspy_h5_path / "unsupported.h4"
        # Rename:
        #file_path.rename(new_file_path)
        #with pytest.raises(IOError, match = "Could not read"):
        #    ms.load(new_file_path)