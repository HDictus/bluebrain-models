"""Methods for models of brain circuits."""
from pathlib import Path
from bluebrain_models.atlas import BBPAtlas
import warnings
import pandas as pd
import numpy as np
from lazy import lazy
import bluepysnap as bp
import quaternion
import tqdm
from analysis_neuro import terms
from analysis_neuro.mtypes import resolve


class ParameterWarning(Warning):
    """Warning for parameters."""


def _extract_prefixed(dataframe, prefix):
    """Get columns of a dataframe which are prefixed with prefix"""
    deprefixed = {col.split(prefix)[1]: dataframe[col]
                  for col in dataframe if col.startswith(prefix)}
    return pd.DataFrame(deprefixed)


SUPPORTED_PARAMETERS = {
    terms.LAYER: "layer of a region as a capitalized string, e.g. L1, L2, L23, SP, RT",
    terms.REGION: "brain region of interest, following the allen brain atlas naming convention",
    terms.MTYPE: "morphological type, can be layer-specific (e.g. L1_TPC) or generic (TPC). see analysis_neuro.mtypes.SUPPORTED_MTYPE_LABELS for list of supported values",
    terms.COLUMN_RADIUS: f"radius of a central column to measure from, in um. Must be passed together with {terms.REGION}. The column will be centered on the {terms.REGION} passed."
}

PARAMS_DESCRIPTION = '\n'.join(': '.join([name, desc]) for name, desc in SUPPORTED_PARAMETERS.items())

PARAMETER_DOCSTRING = f"""
parameters is a dataframe where each column corresponds to a measurement parameter.
The parameter names are found in analysis_neuro.terminology
All parameters are optional, and all can be combined. 
Additional parameters may be passed but will be ignored with a warning.

Both of the following examples are valid:

|MTYPE|LAYER|
|   PC|  L23|
|   BC|  L4 |

|COLUMN_RADIUS|REGION|
|          100|SSp-ll|
|          100|SSp-hl|


The parameters presently supported are:
{PARAMS_DESCRIPTION}
"""

CONN_PARAMETER_DOCSTRING = f"""
{PARAMETER_DOCSTRING}

Additionally, parameters may be prefixed to indicate that they
apply to the pre or post synaptic cell population.
For example:

|POSTSYNAPTIC+MTYPE|PRESYNAPTIC+LAYER|
|            L23_PC|              L5 |
"""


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

    def _column_radius_filter(self, param: dict):
        """Filter cells in a column of a given radius, centered on a region.
        
        requires both REGION and COLUMN_RADIUS from analysis_neuro.terminology
        to be in param.
        """
        if terms.REGION not in param:
            raise ValueError("need a region to center the column on. "
                             f"provided parameters are {param}")
        column_id = (param[terms.REGION], param[terms.COLUMN_RADIUS])
        if column_id in self._columns:
            return self._columns[column_id]

        neurons = self._region_filter(param)
        positions = self._circuit.nodes.get(neurons, properties=['x', 'y', 'z'])
        center = positions.mean(axis=0)
        # pylint: disable=protected-access
        direction_vector = self.atlas._direction_vectors().lookup(center.values)
        displacements = positions - center

        parallel_component = (
            np.dot(displacements, direction_vector)[:, np.newaxis]
            * direction_vector[np.newaxis, :]
        )
        perpendicular_component_size =\
            np.linalg.norm(displacements - parallel_component, axis=-1)
        in_column = perpendicular_component_size < param[terms.COLUMN_RADIUS]
        ids = positions[in_column].index
        self._columns[column_id] = ids
        return ids

    def _layer_filter(self, params: dict):
        """Return cells corresponding to the layer parameter in params."""
        if params[terms.LAYER] == "L23":
            layer = [2, 3]
        else:
            layer = int(params[terms.LAYER][1])
        return self._circuit.nodes.ids({"layer": layer})

    def _region_filter(self, params: dict):
        """Return cells corresponding to the region parameter in params."""
        # pylint: disable=protected-access
        subregions = self.atlas._subregion_acronyms(params[terms.REGION])
        if self._appended_hemisphere:
            subregions = [subregion + "@left" for subregion in subregions] + [
                subregion + "@right" for subregion in subregions
            ]
        ids = self._circuit.nodes.ids({"region": subregions})
        return ids

    def _mtype_filter(self, params: dict):
        """Return cells corresponding to the mtype parameter in params."""
        query = {'mtype': list(resolve(params[terms.MTYPE]))}
        return self._circuit.nodes.ids(query)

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

    
    def cell_count(self, parameters: pd.DataFrame):
        """Measure the total number of cells satisfying the parameters.
        
        parameters determine which cells are included
        {PARAMETER_DOCSTRING}
        
        Returns:
           a dataframe of the same form as parameters with an added column
           terms.CELL_COUNT containing cell counts for each parameter combination.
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

    def cell_ids(self, parameters: pd.DataFrame):
        """Retrieve the unique cell ids for each set of parameters.
        
        parameters determine which cells are included
        {PARAMETER_DOCSTRING}
        
        Returns:
           DataFrame of the form of parameters with a new column CELL_ID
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

    def region_volume(self, parameters: pd.DataFrame):
        """Return the volume in mm^-3 of the regions described in parameters.

        parameters is a DataFrame where each column represents a parameter and each
        row the values of these parameters for a particular measurement. for example:
          |REGION||LAYER|
          |  VISp|   L23|
          |SSP-ll|    L4|

        The parameters are found in analysis_neuro.terminology, presently supported
        are REGION and LAYER

        Returns:
          a DataFrame of the form of parameters with a new column REGION_VOLUME
          where the value is the volume of the region specified by that row in mm^3
          e.g. 
             |REGION||LAYER|REGION_VOLUME|
             |  VISp|   L23|          200|
             |SSP-ll|    L4|          120|

        """
        if terms.HEMISPHERE not in parameters and len(self._hemispheres) == 1:
            return self.atlas.region_volume(
                parameters.assign(**{terms.HEMISPHERE: self._hemispheres[0]})
            )
        return self.atlas.region_volume(parameters)

    def cell_density(self, parameters: pd.DataFrame):
        """Return the density of cells described by parameters.
        
        parameters describe the regions and cell types to be measured
        {PARAMETERS_DOCSTRING}
        
        Returns:
          a Daaframe
        """
        volume = self.region_volume(parameters)
        cell_count = self.cell_count(parameters)
        density = cell_count[terms.CELL_COUNT] / volume[terms.REGION_VOLUME]
        return parameters.assign(**{terms.CELL_DENSITY: density})

    def _iter_pre_post(self, parameters: pd.DataFrame):
        """Yield pre and post synaptic cell parameters.
        
        identify which columns in parameters indicate the presynaptic cell population,
        and which ones indicate the postsynaptic cell population.
        Iterate through the rows and yield tuples of (all_params, pre_params, post_params)
        """
        common_params = [
            col for col in parameters if not (
                col.startswith(terms.PRESYNAPTIC) or col.startswith(terms.POSTSYNAPTIC)
            )
        ]
        presynaptic_only = _extract_prefixed(parameters, terms.PRESYNAPTIC)
        postsynaptic_only = _extract_prefixed(parameters, terms.POSTSYNAPTIC)
        pre_params = pd.concat([presynaptic_only,
                                parameters[common_params]], axis=1)
        post_params = pd.concat([postsynaptic_only,
                                 parameters[common_params]], axis=1)
        for i, row in tqdm.tqdm(parameters.iterrows(), total=parameters.shape[0]):
            yield row, pre_params.loc[i], post_params.loc[i]

    def connection_probability(self, parameters: pd.DataFrame):
        """Return connection probability along pathways defined by parameters.
        
        parameters describe the pre and post synaptic cell populations to measure
        connection probability between.
        {CONN_PARAMETER_DOCSTRING}
        
        Returns:
          a Dataframe of the form of parameters with an additional column
          CONNECTION_PROBABILITY, one value between 0 and 1 for each row
        """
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

    def _cell_positions(self, params: dict):
        ids = self._cell_ids(params)
        return self._circuit.nodes.get(
            bp.circuit_ids.CircuitNodeIds.from_tuples([tuple(t) for t in ids]),
            properties=['x', 'y', 'z'])

    def intersomatic_distance(self, parameters: pd.DataFrame):
        """Return the distances between pairs of cells.
        
        parameters describe the cell poplations to measure distances between.
        {CONN_PARAMETER_DOCSTRING}
        
        Returns:
           a DataFrame with all columns in parameters and INTERSOMATIC_DISTANCE
           one row for each measured pair of cells.
        """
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


for methname in BBPCircuit.__dict__:
    meth = getattr(BBPCircuit, methname)
    if hasattr(meth, '__doc__') and meth.__doc__ is not None:
        docstr =  meth.__doc__
        modified = False
        if '{PARAMETER_DOCSTRING}' in docstr:
            docstr = docstr.format(PARAMETER_DOCSTRING=PARAMETER_DOCSTRING)
            modified = True
        if '{CONN_PARAMETER_DOCSTRING}' in docstr:
            docstr = docstr.format(CONN_PARAMETER_DOCSTRING=CONN_PARAMETER_DOCSTRING)
            modified = True
        if modified:
            meth.__doc__ = docstr
