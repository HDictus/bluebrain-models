"""Model classes for bluebrain model types."""
from pathlib import Path
import warnings
import pandas as pd
import numpy as np
from lazy import lazy
import bluepysnap as bp
import quaternion
import tqdm
from voxcell.nexus.voxelbrain import Atlas
from analysis_neuro import terms
from analysis_neuro.mtypes import resolve


class ParameterWarning(Warning):
    """Warning for parameters."""


def _deprefix(dataframe, prefix):
    deprefixed = {col.split(prefix)[1]: dataframe[col]
                  for col in dataframe if col.startswith(prefix)}
    return pd.DataFrame(deprefixed)


class BBPCircuit:
    """A model representing (part of) a rodent brain."""

    def __init__(self, config_path, label="model"):
        """Initialize from a path to config.json."""
        self._circuit = bp.Circuit(config_path)
        self.config_path = config_path
        self.label = label
        self._columns = {}
        self._cell_groups = {}
        self._cell_filters = {
            terms.LAYER: self._layer_filter,
            terms.REGION: self._region_filter,
            terms.MTYPE: self._mtype_filter,
            terms.COLUMN_RADIUS: self._column_radius_filter
        }

    def _column_radius_filter(self, param):
        """Filter cells in a column of a given radius, centered on a region."""
        if terms.REGION not in param:
            raise ValueError("need a region to center the column on. "
                             f"provided parameters are {param}")
        column_id = (param[terms.REGION], param[terms.COLUMN_RADIUS])
        if column_id in self._columns:
            return self._columns[column_id]

        neurons = self._region_filter(param)
        posns = self._circuit.nodes.get(neurons, properties=['x', 'y', 'z'])
        center = posns.mean(axis=0)
        # pylint: disable=protected-access
        direction_vector = self.atlas._direction_vectors().lookup(center.values)
        displacements = posns - center

        parallel_component = (
            np.dot(displacements, direction_vector)[:, np.newaxis]
            * direction_vector[np.newaxis, :]
        )
        perpendicular_component_size =\
            np.linalg.norm(displacements - parallel_component, axis=-1)
        in_column = perpendicular_component_size < param[terms.COLUMN_RADIUS]
        ids = posns[in_column].index
        self._columns[column_id] = ids
        return ids

    @lazy
    def atlas(self):
        """Atlas associated with this circuit.

        Atlas access via the bluepysnap circuit is coming
        Until then, assume we can use the latest ccfv3 atlas for geometric data
        """
        return BBPAtlas(
            "/gpfs/bbp.cscs.ch/project/proj82/entities/atlas/ThalNCX/20210531/"
        )

    @lazy
    def _appended_hemisphere(self):
        example = self._circuit.nodes.get(1, properties=["region"]).iloc[0, 0]
        return "@left" in example or "@right" in example

    @lazy
    def _hemispheres(self):
        example = self._circuit.nodes.get(
            properties=["hemisphere"])["hemisphere"]
        return example.unique()

    def _layer_filter(self, params):
        if params[terms.LAYER] == "L23":
            layer = [2, 3]
        else:
            layer = int(params[terms.LAYER][1])
        return self._circuit.nodes.ids({"layer": layer})

    def _region_filter(self, params):
        # pylint: disable=protected-access
        subregions = self.atlas._subregion_acronyms(params[terms.REGION])
        if self._appended_hemisphere:
            subregions = [subregion + "@left" for subregion in subregions] + [
                subregion + "@right" for subregion in subregions
            ]
        ids = self._circuit.nodes.ids({"region": subregions})
        return ids

    def _mtype_filter(self, params):
        query = {'mtype': list(resolve(params[terms.MTYPE]))}
        return self._circuit.nodes.ids(query)

    def cell_count(self, parameters):
        """Measure the total number of cells satisfying the parameters.

        parameters: parameter values to measure for
           each parameter is a column, each unique measurement a row
        """
        if parameters is None or len(parameters.columns) == 0:
            ids = self.cell_ids(None)
            return pd.DataFrame({terms.CELL_COUNT: ids.shape[0]}, index=[0])
        cell_count = parameters.copy()
        cell_count[terms.CELL_COUNT] = 0
        paramcols = list(parameters.columns)
        indexed = cell_count.set_index(paramcols)
        ids = self.cell_ids(parameters)
        nonzero_counts = ids.groupby(paramcols)["gid"].nunique()
        indexed.loc[nonzero_counts.index, terms.CELL_COUNT] = nonzero_counts
        return indexed.reset_index()

    def _cell_ids(self, row):
        identifier = tuple(row.items())
        if identifier in self._cell_groups:
            return self._cell_groups[identifier]

        currids = set(self._circuit.nodes.ids())
        for param in row.keys():
            if param not in self._cell_filters:
                warnings.warn(
                    ParameterWarning(
                        f"unknown parameter {param}. ignoring.\n"
                        "Assumption: all cells in the model satisfy"
                        f" the requirement {param}: {row[param]}"
                    )
                )
                continue
            filtered = set(self._cell_filters[param](row))
            currids = filtered.intersection(currids)
        self._cell_groups[identifier] = currids
        return currids

    def cell_ids(self, parameters):
        """Retrieve the unique cell ids for each set of parameters.

        Returns:
           DataFrame with terms.CELL_ID column of cell ids,
              and the corresponding parameters for each id.
              if an id is included in more than one parameter set,
              it is repeated as necessary.
        """
        ids = set(self._circuit.nodes.ids())
        if parameters is None or len(parameters.columns) == 0:
            return pd.DataFrame({"gid": list(ids)})
        data = []
        for _, row in parameters.iterrows():
            currids = self._cell_ids(row)
            data.append(pd.DataFrame(dict(gid=list(currids), **row)))
            data.append(pd.DataFrame(dict(gid=list(currids), **row)))
        return pd.concat(data).reset_index(drop=True)

    def region_volume(self, parameters):
        """Return the volume in mm^-3 of the regions described in parameters.

        Returns:
          a Dataframe with one value for the volume for each row in parameters
        """
        if terms.HEMISPHERE not in parameters and len(self._hemispheres) == 1:
            return self.atlas.region_volume(
                parameters.assign(**{terms.HEMISPHERE: self._hemispheres[0]})
            )
        return self.atlas.region_volume(parameters)

    def cell_density(self, parameters):
        """Return the density of cells described by parameters."""
        volume = self.region_volume(parameters)
        cell_count = self.cell_count(parameters)
        density = cell_count[terms.CELL_COUNT] / volume[terms.REGION_VOLUME]
        return parameters.assign(**{terms.CELL_DENSITY: density})

    def _iter_pre_post(self, parameters):
        """Yield presynaptic and postynaptic cell parameters."""
        common_params = [
            col for col in parameters if not (
                col.startswith(terms.PRESYNAPTIC) or col.startswith(terms.POSTSYNAPTIC)
            )
        ]
        pre_params = pd.concat([_deprefix(parameters, terms.PRESYNAPTIC),
                                parameters[common_params]], axis=1)
        post_params = pd.concat([_deprefix(parameters, terms.POSTSYNAPTIC),
                                 parameters[common_params]], axis=1)
        for i, row in tqdm.tqdm(parameters.iterrows(), total=parameters.shape[0]):
            yield row, pre_params.loc[i], post_params.loc[i]

    def connection_probability(self, parameters):
        """Return connprob along pathways defined by parameters."""
        connprobs = []

        for _, preparams, postparams in self._iter_pre_post(parameters):
            pre = self._cell_ids(preparams)
            post = self._cell_ids(postparams)

            npairs = len(pre) * len(post)
            if npairs == 0:
                connprobs.append(np.nan)
                continue
            edge_ids = self._circuit.edges.pathway_edges(
                source=bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in pre]),
                target=bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in post]),
                properties=['@source_node', '@target_node'])
            nedges = len(edge_ids.groupby(['@source_node', '@target_node']).sum())
            connprobs.append(nedges / npairs)
        return parameters.assign(**{terms.CONNECTION_PROBABILITY: connprobs})

    def _cell_positions(self, params):
        ids = self._cell_ids(params)
        return self._circuit.nodes.get(
            bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in ids]),
            properties=['x', 'y', 'z'])

    def intersomatic_distance(self, parameters):
        """Return the distances between pairs of cells."""
        frames = []
        for params, pre, post in self._iter_pre_post(parameters):
            preposns = self._cell_positions(pre)
            postposns = self._cell_positions(post)
            dists = np.linalg.norm(
                preposns.values[np.newaxis] - postposns.values[..., np.newaxis, :],
                axis=-1).flatten()
            frames.append(pd.DataFrame(
                dict(**params, **{terms.INTERSOMATIC_DISTANCE: dists})))
        return pd.concat(frames)


class BBPAtlas:
    """A model representing compositional and geometric brain data.

    Currently only supports CCFV3 allen institute mouse atlas.
    """

    def __init__(self, atlas_path, label="atlas"):
        """Initialize from a path to the atlas directory."""
        self._path = Path(atlas_path)
        self._atlas = Atlas.open(atlas_path)
        self.label = label
        self._mask_functions = {
            terms.LAYER: self._layer_mask,
            terms.REGION: self._region_mask,
            terms.HEMISPHERE: self._hemisphere_mask,
        }

    @lazy
    def _voxel_volume_mm3(self):
        return self._atlas.load_data("brain_regions").voxel_volume * 1e-9

    def _mask(self, parameters: dict):
        """Return a mask for parameters.

        Returns:
          N,J,K boolean numpy array representing the region described by
          parameters
        """
        voxeldata = self._atlas.load_data("brain_regions")
        masks = [voxeldata.raw != 0]
        for param in parameters:
            if param in self._mask_functions:
                masks.append(
                    self._mask_functions[param](parameters))
        return voxeldata.with_data(np.all(masks, axis=0))

    def cell_density(self, parameters: pd.DataFrame):
        """Measure the density of cells in mm/um^3."""
        densities = self._densities(parameters)
        masks = self._masks(parameters)
        return parameters.assign(
            **{terms.CELL_DENSITY:
               [d[m].mean() for d, m in zip(densities, masks)]}
        )

    def _masks(self, parameters):
        for _, row in parameters.iterrows():
            yield self._mask(dict(**row)).raw

    def _densities(self, parameters):
        total = sum(
            self._atlas.load_data(f"[cell_density]{sclass}").raw
            for sclass in ("EXC", "INH")
        )
        return [total for _ in range(parameters.shape[0])]

    def cell_count(self, parameters):
        """Return the total number of cells described by parameters."""
        densities = self._densities(parameters)
        masks = self._masks(parameters)
        counts = [
            d[m].mean() * m.sum() * self._voxel_volume_mm3
            for d, m in zip(densities, masks)
        ]
        return parameters.assign(**{terms.CELL_COUNT: counts})

    def region_volume(self, parameters):
        """Return the volume occupied by the region described by parameters."""
        masks = list(self._masks(parameters))
        volumes = [m.sum() * self._voxel_volume_mm3 for m in masks]
        return parameters.assign(**{terms.REGION_VOLUME: volumes})

    def _layer_mask(self, parameters):
        layer = parameters[terms.LAYER]
        assert isinstance(layer, str), f"unknown layer format {layer}"
        if layer.startswith("L"):
            return self._isocortex_layer(layer)
        return self._hippocampus_layer(layer)

    def _hippocampus_layer(self, layer):
        assert layer in ("SP", "SO", "SR", "SLM"), f"unrecognized layer: {layer}"
        hippocampus = self._atlas.get_region_mask("HIP").raw
        return np.logical_and(
            self._atlas.get_region_mask(f"@.*{layer.lower()}$").raw, hippocampus
        )

    def _isocortex_layer(self, layer):
        if layer == "L23":
            return self._atlas.get_region_mask("@.*[23]$").raw
        if layer.endswith("a") or layer.endswith("b"):
            return self._atlas.get_region_mask(f"@.*{layer[1:]}$").raw
        assert layer[1:] in "123456", f"unknown layer format {layer}"
        return self._atlas.get_region_mask(f"@.*{layer[1:]}[ab]?$").raw

    def _region_mask(self, parameters):
        return self._atlas.get_region_mask(parameters[terms.REGION]).raw

    def _hemisphere_mask(self, parameters):
        brain_regions = self._atlas.load_data("brain_regions")
        halfway = int(np.ceil(brain_regions.shape[2] / 2))
        out = brain_regions.raw > 0
        if parameters[terms.HEMISPHERE] == "left":
            out[:, :, :halfway] = 0
            return out
        out[:, :, halfway:] = 0
        return out

    def _subregion_acronyms(self, acronym):
        """Get all the acronyms which are subregions of acronym."""
        atlas = self._atlas
        rmap = atlas.load_region_map()
        ids = rmap.find(acronym, "acronym", with_descendants=True)
        return [rmap.get(id_, "acronym") for id_ in ids]

    def _direction_vectors(self):
        """Get VoxelData of all direction vectors."""
        if (self._path / 'direction-vectors.nrrd').exists():
            return self._atlas.load_data('direction-vectors')
        ori = self._atlas.load_data('orientation')
        direction_vectors = quaternion.rotate_vectors(
            quaternion.from_float_array(ori.raw), [0, 1, 0])
        vdata = ori.with_data(direction_vectors)
        vdata.save_nrrd(str(self._path / 'direction-vectors.nrrd'))
        return vdata
