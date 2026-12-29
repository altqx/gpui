use accesskit::Role;
use accesskit_consumer::{FilterResult, Node, NodeId};

use crate::{Error, PlatformNode, Result, filters::filter};

fn to_i32(value: usize) -> i32 {
    value.try_into().unwrap_or(i32::MAX)
}

pub(crate) fn is_table(node: &Node) -> bool {
    node.data().row_count().is_some() && node.data().column_count().is_some()
}

pub(crate) fn is_table_cell(node: &Node) -> bool {
    position(node).is_some() && containing_table(node).is_some()
}

fn position(node: &Node) -> Option<(i32, i32)> {
    let column = node.data().column_index()?;
    Some((to_i32(row_index(node)?), to_i32(column)))
}

fn row_index(node: &Node) -> Option<usize> {
    node.data()
        .row_index()
        .or_else(|| containing_row(node)?.data().row_index())
}

fn containing_row<'a>(node: &Node<'a>) -> Option<Node<'a>> {
    std::iter::successors(node.parent(), |ancestor| ancestor.parent())
        .take_while(|ancestor| !is_table(ancestor))
        .find(|ancestor| ancestor.role() == Role::Row)
}

fn is_in_selected_row(cell: &Node) -> bool {
    containing_row(cell)
        .and_then(|row| row.is_selected())
        .or(cell.is_selected())
        == Some(true)
}

fn containing_table<'a>(node: &Node<'a>) -> Option<Node<'a>> {
    node.filtered_parent(&|parent| match filter(parent) {
        FilterResult::Include if !is_table(parent) => FilterResult::ExcludeNode,
        result => result,
    })
}

fn cells<'a>(table: &Node<'a>) -> impl Iterator<Item = (Node<'a>, (i32, i32))> {
    table
        .filtered_children(|child| match filter(child) {
            FilterResult::Include if position(child).is_none() => FilterResult::ExcludeNode,
            result => result,
        })
        .filter_map(|cell| position(&cell).map(|position| (cell, position)))
}

fn indexed_children<'a>(table: &Node<'a>) -> Vec<Node<'a>> {
    let children: Vec<_> = table.filtered_children(filter).collect();
    if children.iter().any(|child| position(child).is_some()) {
        return children;
    }
    table
        .filtered_children(|child| match filter(child) {
            FilterResult::Include if matches!(child.role(), Role::Row | Role::RowGroup) => {
                FilterResult::ExcludeNode
            }
            result => result,
        })
        .collect()
}

fn column_header<'a>(table: &Node<'a>, column: i32) -> Option<Node<'a>> {
    table
        .filtered_children(|child| match filter(child) {
            FilterResult::Include if child.role() != Role::ColumnHeader => {
                FilterResult::ExcludeNode
            }
            result => result,
        })
        .find(|header| header.data().column_index().map(to_i32) == Some(column))
}

fn selected_rows(table: &Node) -> Vec<i32> {
    let mut rows: Vec<i32> = cells(table)
        .filter(|(cell, _)| is_in_selected_row(cell))
        .map(|(_, (row, _))| row)
        .collect();
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// Tables and their cells. Apps with long tables only provide some of the rows,
/// so cells and selected rows outside of those aren't found.
impl PlatformNode {
    fn resolve_table<T>(&self, f: impl FnOnce(Node) -> Result<T>) -> Result<T> {
        self.resolve(|node| {
            if is_table(&node) {
                f(node)
            } else {
                Err(Error::UnsupportedInterface)
            }
        })
    }

    fn resolve_cell<T>(&self, f: impl FnOnce(Node, Node, (i32, i32)) -> T) -> Result<T> {
        self.resolve(|node| {
            let position = position(&node).ok_or(Error::UnsupportedInterface)?;
            let table = containing_table(&node).ok_or(Error::UnsupportedInterface)?;
            Ok(f(node, table, position))
        })
    }

    pub fn row_count(&self) -> Result<i32> {
        self.resolve_table(|table| Ok(table.data().row_count().map_or(0, to_i32)))
    }

    pub fn column_count(&self) -> Result<i32> {
        self.resolve_table(|table| Ok(table.data().column_count().map_or(0, to_i32)))
    }

    pub fn cell_at(&self, row: i32, column: i32) -> Result<Option<NodeId>> {
        self.resolve_table(|table| {
            Ok(cells(&table)
                .find(|(_, position)| *position == (row, column))
                .map(|(cell, _)| cell.id()))
        })
    }

    /// The child of this table at `index`, if that child is a cell. In a table whose
    /// cells are all inside of rows, those cells are counted instead of the rows.
    pub fn cell_at_index(&self, index: i32) -> Result<Option<NodeId>> {
        self.resolve_table(|table| {
            Ok(usize::try_from(index)
                .ok()
                .and_then(|index| indexed_children(&table).into_iter().nth(index))
                .filter(|child| position(child).is_some())
                .map(|cell| cell.id()))
        })
    }

    pub fn index_at(&self, row: i32, column: i32) -> Result<Option<i32>> {
        self.resolve_table(|table| {
            Ok(indexed_children(&table)
                .iter()
                .position(|child| position(child) == Some((row, column)))
                .map(to_i32))
        })
    }

    pub fn column_header(&self, column: i32) -> Result<Option<NodeId>> {
        self.resolve_table(|table| Ok(column_header(&table, column).map(|header| header.id())))
    }

    pub fn selected_rows(&self) -> Result<Vec<i32>> {
        self.resolve_table(|table| Ok(selected_rows(&table)))
    }

    pub fn containing_table(&self) -> Result<NodeId> {
        self.resolve_cell(|_, table, _| table.id())
    }

    /// The zero-based row and column of this cell.
    pub fn cell_position(&self) -> Result<(i32, i32)> {
        self.resolve_cell(|_, _, position| position)
    }

    /// How many rows and columns this cell covers.
    pub fn cell_span(&self) -> Result<(i32, i32)> {
        self.resolve_cell(|cell, _, _| {
            let data = cell.data();
            (
                data.row_span().map_or(1, to_i32),
                data.column_span().map_or(1, to_i32),
            )
        })
    }

    pub fn cell_column_header(&self) -> Result<Option<NodeId>> {
        self.resolve_cell(|_, table, (_, column)| {
            column_header(&table, column).map(|header| header.id())
        })
    }
}

#[cfg(test)]
mod tests {
    use accesskit::{
        ActionHandler, ActionRequest, Node, NodeId as LocalNodeId, Role, Tree, TreeId, TreeUpdate,
    };
    use atspi_common::Interface;

    use crate::{
        Adapter, AdapterCallback, AppContext, Error, Event, InterfaceSet, NodeId, WindowBounds,
    };

    struct Ignore;

    impl AdapterCallback for Ignore {
        fn register_interfaces(&self, _: &Adapter, _: NodeId, _: InterfaceSet) {}
        fn unregister_interfaces(&self, _: &Adapter, _: NodeId, _: InterfaceSet) {}
        fn emit_event(&self, _: &Adapter, _: Event) {}
    }

    impl ActionHandler for Ignore {
        fn do_action(&mut self, _: ActionRequest) {}
    }

    fn header(label: &str, column: usize) -> Node {
        let mut node = Node::new(Role::ColumnHeader);
        node.set_label(label);
        node.set_column_index(column);
        node
    }

    fn cell(row: usize, column: usize, selected: bool) -> Node {
        let mut node = Node::new(Role::GridCell);
        node.set_row_index(row);
        node.set_column_index(column);
        node.set_selected(selected);
        node
    }

    fn table(children: Vec<Node>, nested: Vec<(LocalNodeId, Node)>) -> Adapter {
        let mut table = Node::new(Role::Table);
        table.set_row_count(500);
        table.set_column_count(2);
        let ids = (1..).map(LocalNodeId).take(children.len());
        table.set_children(ids.clone().collect::<Vec<_>>());
        let mut nodes: Vec<_> = ids.zip(children).collect();
        nodes.extend(nested);
        nodes.push((LocalNodeId(0), table));
        let update = TreeUpdate {
            nodes,
            tree: Some(Tree::new(LocalNodeId(0))),
            tree_id: TreeId::ROOT,
            focus: LocalNodeId(0),
        };
        Adapter::new(
            &AppContext::new(None),
            Ignore,
            update,
            true,
            WindowBounds::default(),
            Ignore,
        )
    }

    #[test]
    fn a_table_with_only_some_of_its_rows_answers_for_those() -> crate::Result<()> {
        let cell_in_row = LocalNodeId(100);
        let mut cell_without_row = Node::new(Role::Cell);
        cell_without_row.set_column_index(1);
        let mut row = Node::new(Role::Row);
        row.set_row_index(44);
        row.set_selected(true);
        row.set_children([cell_in_row]);
        let children = vec![
            header("Start", 0),
            header("Text", 1),
            cell(41, 0, false),
            cell(41, 1, false),
            cell(42, 0, true),
            cell(42, 1, true),
            row,
        ];
        let nested = vec![(cell_in_row, cell_without_row)];
        let rows_only = table(vec![children[6].clone()], nested.clone());
        let adapter = table(children, nested);
        let table = adapter.platform_node(adapter.root_id());
        let child = |index| table.child_at_index(index).map(Option::unwrap);

        assert!(table.interfaces()?.contains(Interface::Table));
        assert_eq!((table.row_count()?, table.column_count()?), (500, 2));
        assert_eq!(table.cell_at(42, 1)?, Some(child(5)?));
        assert_eq!(table.cell_at_index(5)?, Some(child(5)?));
        assert_eq!(table.index_at(42, 1)?, Some(5));
        for (row, column) in [(43, 1), (42, 2), (-1, 0)] {
            assert_eq!(table.cell_at(row, column)?, None);
        }
        assert_eq!(table.cell_at_index(0)?, None);
        assert_eq!(table.selected_rows()?, [42, 44]);

        let cell = table.relative(child(5)?);
        assert!(cell.interfaces()?.contains(Interface::TableCell));
        assert_eq!(cell.containing_table()?, table.id());
        assert_eq!(
            (cell.cell_position()?, cell.cell_span()?),
            ((42, 1), (1, 1))
        );
        assert_eq!(cell.cell_column_header()?, Some(child(1)?));

        let cell = table.relative(table.cell_at(44, 1)?.unwrap());
        assert_eq!(
            cell.id(),
            table.relative(child(6)?).child_at_index(0)?.unwrap()
        );
        assert!(cell.interfaces()?.contains(Interface::TableCell));
        assert_eq!(cell.cell_position()?, (44, 1));
        assert_eq!(table.index_at(44, 1)?, None);
        assert_eq!(table.cell_at_index(6)?, None);
        let rows_only = rows_only.platform_node(rows_only.root_id());
        assert_eq!(rows_only.index_at(44, 1)?, Some(0));
        assert_eq!(rows_only.cell_at_index(0)?, rows_only.cell_at(44, 1)?);

        let header = table.relative(child(1)?);
        assert!(!header.interfaces()?.contains(Interface::TableCell));
        assert!(matches!(
            header.cell_position(),
            Err(Error::UnsupportedInterface)
        ));
        Ok(())
    }
}
