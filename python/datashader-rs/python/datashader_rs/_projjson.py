"""PROJJSON of the CRSs `write_geoparquet` writes without pyproj, as pyproj 3 writes them."""

import json

PROJJSON = {
    "OGC:CRS84": json.loads(
        '{"type":"GeographicCRS","name":"WGS 84 (CRS84)","datum_ensemble":{"name":"World Geodetic System 1984'
        ' ensemble","members":[{"name":"World Geodetic System 1984 (Transit)","id":{"authority":"EPSG","code"'
        ':1166}},{"name":"World Geodetic System 1984 (G730)","id":{"authority":"EPSG","code":1152}},{"name":"'
        'World Geodetic System 1984 (G873)","id":{"authority":"EPSG","code":1153}},{"name":"World Geodetic Sy'
        'stem 1984 (G1150)","id":{"authority":"EPSG","code":1154}},{"name":"World Geodetic System 1984 (G1674'
        ')","id":{"authority":"EPSG","code":1155}},{"name":"World Geodetic System 1984 (G1762)","id":{"author'
        'ity":"EPSG","code":1156}},{"name":"World Geodetic System 1984 (G2139)","id":{"authority":"EPSG","cod'
        'e":1309}},{"name":"World Geodetic System 1984 (G2296)","id":{"authority":"EPSG","code":1383}}],"elli'
        'psoid":{"name":"WGS 84","semi_major_axis":6378137,"inverse_flattening":298.257223563},"accuracy":"2.'
        '0","id":{"authority":"EPSG","code":6326}},"coordinate_system":{"subtype":"ellipsoidal","axis":[{"nam'
        'e":"Geodetic longitude","abbreviation":"Lon","direction":"east","unit":"degree"},{"name":"Geodetic l'
        'atitude","abbreviation":"Lat","direction":"north","unit":"degree"}]},"scope":"Not known.","area":"Wo'
        'rld.","bbox":{"south_latitude":-90,"west_longitude":-180,"north_latitude":90,"east_longitude":180},"'
        'id":{"authority":"OGC","code":"CRS84"}}'
    ),
    "EPSG:4326": json.loads(
        '{"type":"GeographicCRS","name":"WGS 84","datum_ensemble":{"name":"World Geodetic System 1984 ensembl'
        'e","members":[{"name":"World Geodetic System 1984 (Transit)","id":{"authority":"EPSG","code":1166}},'
        '{"name":"World Geodetic System 1984 (G730)","id":{"authority":"EPSG","code":1152}},{"name":"World Ge'
        'odetic System 1984 (G873)","id":{"authority":"EPSG","code":1153}},{"name":"World Geodetic System 198'
        '4 (G1150)","id":{"authority":"EPSG","code":1154}},{"name":"World Geodetic System 1984 (G1674)","id":'
        '{"authority":"EPSG","code":1155}},{"name":"World Geodetic System 1984 (G1762)","id":{"authority":"EP'
        'SG","code":1156}},{"name":"World Geodetic System 1984 (G2139)","id":{"authority":"EPSG","code":1309}'
        '},{"name":"World Geodetic System 1984 (G2296)","id":{"authority":"EPSG","code":1383}}],"ellipsoid":{'
        '"name":"WGS 84","semi_major_axis":6378137,"inverse_flattening":298.257223563},"accuracy":"2.0","id":'
        '{"authority":"EPSG","code":6326}},"coordinate_system":{"subtype":"ellipsoidal","axis":[{"name":"Geod'
        'etic latitude","abbreviation":"Lat","direction":"north","unit":"degree"},{"name":"Geodetic longitude'
        '","abbreviation":"Lon","direction":"east","unit":"degree"}]},"scope":"Horizontal component of 3D sys'
        'tem.","area":"World.","bbox":{"south_latitude":-90,"west_longitude":-180,"north_latitude":90,"east_l'
        'ongitude":180},"id":{"authority":"EPSG","code":4326}}'
    ),
    "EPSG:3857": json.loads(
        '{"type":"ProjectedCRS","name":"WGS 84 / Pseudo-Mercator","base_crs":{"type":"GeographicCRS","name":"'
        'WGS 84","datum_ensemble":{"name":"World Geodetic System 1984 ensemble","members":[{"name":"World Geo'
        'detic System 1984 (Transit)","id":{"authority":"EPSG","code":1166}},{"name":"World Geodetic System 1'
        '984 (G730)","id":{"authority":"EPSG","code":1152}},{"name":"World Geodetic System 1984 (G873)","id":'
        '{"authority":"EPSG","code":1153}},{"name":"World Geodetic System 1984 (G1150)","id":{"authority":"EP'
        'SG","code":1154}},{"name":"World Geodetic System 1984 (G1674)","id":{"authority":"EPSG","code":1155}'
        '},{"name":"World Geodetic System 1984 (G1762)","id":{"authority":"EPSG","code":1156}},{"name":"World'
        ' Geodetic System 1984 (G2139)","id":{"authority":"EPSG","code":1309}},{"name":"World Geodetic System'
        ' 1984 (G2296)","id":{"authority":"EPSG","code":1383}}],"ellipsoid":{"name":"WGS 84","semi_major_axis'
        '":6378137,"inverse_flattening":298.257223563},"accuracy":"2.0","id":{"authority":"EPSG","code":6326}'
        '},"coordinate_system":{"subtype":"ellipsoidal","axis":[{"name":"Geodetic latitude","abbreviation":"L'
        'at","direction":"north","unit":"degree"},{"name":"Geodetic longitude","abbreviation":"Lon","directio'
        'n":"east","unit":"degree"}]},"id":{"authority":"EPSG","code":4326}},"conversion":{"name":"Popular Vi'
        'sualisation Pseudo-Mercator","method":{"name":"Popular Visualisation Pseudo Mercator","id":{"authori'
        'ty":"EPSG","code":1024}},"parameters":[{"name":"Latitude of natural origin","value":0,"unit":"degree'
        '","id":{"authority":"EPSG","code":8801}},{"name":"Longitude of natural origin","value":0,"unit":"deg'
        'ree","id":{"authority":"EPSG","code":8802}},{"name":"False easting","value":0,"unit":"metre","id":{"'
        'authority":"EPSG","code":8806}},{"name":"False northing","value":0,"unit":"metre","id":{"authority":'
        '"EPSG","code":8807}}]},"coordinate_system":{"subtype":"Cartesian","axis":[{"name":"Easting","abbrevi'
        'ation":"X","direction":"east","unit":"metre"},{"name":"Northing","abbreviation":"Y","direction":"nor'
        'th","unit":"metre"}]},"scope":"Web mapping and visualisation.","area":"World between 85.06\\u00b0S an'
        'd 85.06\\u00b0N.","bbox":{"south_latitude":-85.06,"west_longitude":-180,"north_latitude":85.06,"east_'
        'longitude":180},"id":{"authority":"EPSG","code":3857}}'
    ),
}
