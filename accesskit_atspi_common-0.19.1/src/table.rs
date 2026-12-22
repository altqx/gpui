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
    let data = node.data();
    Some((to_i32(data.row_index()?), to_i32(data.column_index()?)))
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
        .filter(|(cell, _)| cell.is_selected() == Some(true))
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

    /// The child of this table at `index`, if that child is a cell.
    pub fn cell_at_index(&self, index: i32) -> Result<Option<NodeId>> {
        self.resolve_table(|table| {
            Ok(usize::try_from(index)
                .ok()
                .and_then(|index| table.filtered_children(&filter).nth(index))
                .filter(|child| position(child).is_some())
                .map(|cell| cell.id()))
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

    #[test]
    fn a_table_with_only_some_of_its_rows_answers_for_those() -> crate::Result<()> {
        let mut table = Node::new(Role::Table);
        table.set_row_count(500);
        table.set_column_count(2);
        let children = [
            header("Start", 0),
            header("Text", 1),
            cell(41, 0, false),
            cell(41, 1, false),
            cell(42, 0, true),
            cell(42, 1, true),
        ];
        let ids = (1..).map(LocalNodeId).take(children.len());
        table.set_children(ids.clone().collect::<Vec<_>>());
        let mut nodes: Vec<_> = ids.zip(children).collect();
        nodes.push((LocalNodeId(0), table));
        let update = TreeUpdate {
            nodes,
            tree: Some(Tree::new(LocalNodeId(0))),
            tree_id: TreeId::ROOT,
            focus: LocalNodeId(0),
        };
        let context = AppContext::new(None);
        let adapter = Adapter::new(
            &context,
            Ignore,
            update,
            true,
            WindowBounds::default(),
            Ignore,
        );
        let table = adapter.platform_node(adapter.root_id());
        let child = |index| table.child_at_index(index).map(Option::unwrap);

        assert!(table.interfaces()?.contains(Interface::Table));
        assert_eq!((table.row_count()?, table.column_count()?), (500, 2));
        assert_eq!(table.cell_at(42, 1)?, Some(child(5)?));
        assert_eq!(table.cell_at_index(5)?, Some(child(5)?));
        for (row, column) in [(43, 1), (42, 2), (-1, 0)] {
            assert_eq!(table.cell_at(row, column)?, None);
        }
        assert_eq!(table.cell_at_index(0)?, None);
        assert_eq!(table.selected_rows()?, [42]);

        let cell = table.relative(child(5)?);
        assert!(cell.interfaces()?.contains(Interface::TableCell));
        assert_eq!(cell.containing_table()?, table.id());
        assert_eq!(
            (cell.cell_position()?, cell.cell_span()?),
            ((42, 1), (1, 1))
        );
        assert_eq!(cell.cell_column_header()?, Some(child(1)?));

        let header = table.relative(child(1)?);
        assert!(!header.interfaces()?.contains(Interface::TableCell));
        assert!(matches!(
            header.cell_position(),
            Err(Error::UnsupportedInterface)
        ));
        Ok(())
    }
}
