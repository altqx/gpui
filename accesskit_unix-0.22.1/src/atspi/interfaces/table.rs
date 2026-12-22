use accesskit_atspi_common::{NodeId, PlatformNode};
use zbus::{fdo, interface, names::OwnedUniqueName};

use crate::atspi::{ObjectId, OwnedObjectAddress};

struct TableNode {
    bus_name: OwnedUniqueName,
    node: PlatformNode,
}

impl TableNode {
    fn map_error(&self) -> impl '_ + FnOnce(accesskit_atspi_common::Error) -> fdo::Error {
        |error| crate::util::map_error_from_node(&self.node, error)
    }

    fn address(&self, node: Option<NodeId>) -> OwnedObjectAddress {
        let id = node.map(|node| ObjectId::Node {
            adapter: self.node.adapter_id(),
            node,
        });
        super::optional_object_address(self.bus_name.inner(), id).0
    }
}

pub(crate) struct TableInterface(TableNode);

impl TableInterface {
    pub fn new(bus_name: OwnedUniqueName, node: PlatformNode) -> Self {
        Self(TableNode { bus_name, node })
    }

    fn cell_at_index(&self, index: i32) -> fdo::Result<Option<PlatformNode>> {
        let node = &self.0.node;
        let cell = node.cell_at_index(index).map_err(self.0.map_error())?;
        Ok(cell.map(|cell| node.relative(cell)))
    }

    fn cell_at(&self, row: i32, column: i32) -> fdo::Result<Option<PlatformNode>> {
        let node = &self.0.node;
        let cell = node.cell_at(row, column).map_err(self.0.map_error())?;
        Ok(cell.map(|cell| node.relative(cell)))
    }

    fn position_at_index(&self, index: i32) -> fdo::Result<(i32, i32)> {
        self.cell_at_index(index)?.map_or(Ok((-1, -1)), |cell| {
            cell.cell_position().map_err(self.0.map_error())
        })
    }

    fn span_at(&self, row: i32, column: i32) -> fdo::Result<(i32, i32)> {
        self.cell_at(row, column)?.map_or(Ok((0, 0)), |cell| {
            cell.cell_span().map_err(self.0.map_error())
        })
    }
}

#[interface(name = "org.a11y.atspi.Table")]
impl TableInterface {
    #[zbus(property)]
    fn n_rows(&self) -> fdo::Result<i32> {
        self.0.node.row_count().map_err(self.0.map_error())
    }

    #[zbus(property)]
    fn n_columns(&self) -> fdo::Result<i32> {
        self.0.node.column_count().map_err(self.0.map_error())
    }

    #[zbus(property)]
    fn n_selected_rows(&self) -> fdo::Result<i32> {
        Ok(self.get_selected_rows()?.len() as i32)
    }

    #[zbus(property)]
    fn n_selected_columns(&self) -> i32 {
        0
    }

    #[zbus(property)]
    fn caption(&self) -> OwnedObjectAddress {
        OwnedObjectAddress::null()
    }

    #[zbus(property)]
    fn summary(&self) -> OwnedObjectAddress {
        OwnedObjectAddress::null()
    }

    fn get_accessible_at(&self, row: i32, column: i32) -> fdo::Result<(OwnedObjectAddress,)> {
        let cell = self.cell_at(row, column)?;
        Ok((self.0.address(cell.map(|cell| cell.id())),))
    }

    fn get_index_at(&self, row: i32, column: i32) -> fdo::Result<i32> {
        self.cell_at(row, column)?.map_or(Ok(-1), |cell| {
            cell.index_in_parent().map_err(self.0.map_error())
        })
    }

    fn get_row_at_index(&self, index: i32) -> fdo::Result<i32> {
        Ok(self.position_at_index(index)?.0)
    }

    fn get_column_at_index(&self, index: i32) -> fdo::Result<i32> {
        Ok(self.position_at_index(index)?.1)
    }

    fn get_row_description(&self, _row: i32) -> String {
        String::new()
    }

    fn get_column_description(&self, column: i32) -> fdo::Result<String> {
        let node = &self.0.node;
        let header = node.column_header(column).map_err(self.0.map_error())?;
        header.map_or(Ok(String::new()), |header| {
            node.relative(header).name().map_err(self.0.map_error())
        })
    }

    fn get_row_extent_at(&self, row: i32, column: i32) -> fdo::Result<i32> {
        Ok(self.span_at(row, column)?.0)
    }

    fn get_column_extent_at(&self, row: i32, column: i32) -> fdo::Result<i32> {
        Ok(self.span_at(row, column)?.1)
    }

    fn get_row_header(&self, _row: i32) -> (OwnedObjectAddress,) {
        (OwnedObjectAddress::null(),)
    }

    fn get_column_header(&self, column: i32) -> fdo::Result<(OwnedObjectAddress,)> {
        let header = self.0.node.column_header(column);
        Ok((self.0.address(header.map_err(self.0.map_error())?),))
    }

    fn get_selected_rows(&self) -> fdo::Result<Vec<i32>> {
        self.0.node.selected_rows().map_err(self.0.map_error())
    }

    fn get_selected_columns(&self) -> Vec<i32> {
        Vec::new()
    }

    fn is_row_selected(&self, row: i32) -> fdo::Result<bool> {
        Ok(self.get_selected_rows()?.contains(&row))
    }

    fn is_column_selected(&self, _column: i32) -> bool {
        false
    }

    fn is_selected(&self, row: i32, _column: i32) -> fdo::Result<bool> {
        self.is_row_selected(row)
    }

    fn add_row_selection(&self, _row: i32) -> bool {
        false
    }

    fn add_column_selection(&self, _column: i32) -> bool {
        false
    }

    fn remove_row_selection(&self, _row: i32) -> bool {
        false
    }

    fn remove_column_selection(&self, _column: i32) -> bool {
        false
    }

    fn get_row_column_extents_at_index(
        &self,
        index: i32,
    ) -> fdo::Result<(bool, i32, i32, i32, i32, bool)> {
        let Some(cell) = self.cell_at_index(index)? else {
            return Ok((false, -1, -1, 0, 0, false));
        };
        let (row, column) = cell.cell_position().map_err(self.0.map_error())?;
        let (rows, columns) = cell.cell_span().map_err(self.0.map_error())?;
        Ok((true, row, column, rows, columns, self.is_row_selected(row)?))
    }
}

pub(crate) struct TableCellInterface(TableNode);

impl TableCellInterface {
    pub fn new(bus_name: OwnedUniqueName, node: PlatformNode) -> Self {
        Self(TableNode { bus_name, node })
    }

    fn cell_span(&self) -> fdo::Result<(i32, i32)> {
        self.0.node.cell_span().map_err(self.0.map_error())
    }
}

#[interface(name = "org.a11y.atspi.TableCell")]
impl TableCellInterface {
    #[zbus(property)]
    fn column_span(&self) -> fdo::Result<i32> {
        Ok(self.cell_span()?.1)
    }

    #[zbus(property)]
    fn row_span(&self) -> fdo::Result<i32> {
        Ok(self.cell_span()?.0)
    }

    #[zbus(property)]
    fn position(&self) -> fdo::Result<(i32, i32)> {
        self.0.node.cell_position().map_err(self.0.map_error())
    }

    #[zbus(property)]
    fn table(&self) -> fdo::Result<OwnedObjectAddress> {
        let table = self.0.node.containing_table();
        Ok(self.0.address(Some(table.map_err(self.0.map_error())?)))
    }

    fn get_column_header_cells(&self) -> fdo::Result<Vec<OwnedObjectAddress>> {
        let header = self.0.node.cell_column_header();
        let header = header.map_err(self.0.map_error())?;
        Ok(header
            .map(|header| self.0.address(Some(header)))
            .into_iter()
            .collect())
    }

    fn get_row_header_cells(&self) -> Vec<OwnedObjectAddress> {
        Vec::new()
    }

    fn get_row_column_span(&self) -> fdo::Result<(bool, i32, i32, i32, i32)> {
        let (row, column) = self.position()?;
        let (rows, columns) = self.cell_span()?;
        Ok((true, row, column, rows, columns))
    }
}
