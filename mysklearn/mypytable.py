from mysklearn import myutils

from mysklearn import myutils

import copy
import csv
from tabulate import tabulate

class MyPyTable:
    """Represents a 2D table of data with column names.

    Attributes:
        column_names (list of str): M column names
        data (list of list of obj): 2D data structure storing mixed type data.
            There are N rows by M columns.
    """

    def __init__(self, column_names=None, data=None):
        """Initializer for MyPyTable.

        Parameters:
            column_names (list of str): initial M column names (None if empty)
            data (list of list of obj): initial table data in shape NxM (None if empty)
        """
        if column_names is None:
            column_names = []
        self.column_names = copy.deepcopy(column_names)
        if data is None:
            data = []
        self.data = copy.deepcopy(data)

    def pretty_print(self):
        """Prints the table in a nicely formatted grid structure."""
        print(tabulate(self.data, headers=self.column_names))

    def get_shape(self):
        """Computes the dimension of the table (N x M).

        Returns:
            tuple: (N, M) where N is number of rows and M is number of columns
        """

        M = len(self.column_names)
        N = len(self.data)


        return N,M

    def get_column(self, col_identifier, include_missing_values=True):
        """Extracts a column from the table data as a list.

        Parameters:
            col_identifier (str or int): string for a column name or int
                for a column index
            include_missing_values (bool): True if missing values ("NA")
                should be included in the column, False otherwise.

        Returns:
            list of obj: 1D list of values in the column

        Raises:
            ValueError: if col_identifier is invalid
        """
        if isinstance(col_identifier, str):
            col_index = self.column_names.index(col_identifier)
        elif isinstance(col_identifier, int):
            col_index = col_identifier
        else:
            raise ValueError("Invalid column identifier, needs to be string or int")
        
        if col_index < 0 or col_index >= len(self.column_names):
            raise ValueError("Invalid column index")
        
        col_list = []
        for row in self.data:
            value = row[col_index]
            if include_missing_values == True:
                col_list.append(value)
            else:
                if value != "NA":
                    col_list.append(value)
        
        return col_list


    def convert_to_numeric(self):
        """Try to convert each value in the table to a numeric type (float).

        Notes:
            Leaves values as-is that cannot be converted to numeric.
        """

        for row in self.data:
            for i in range(len(self.column_names)):
                try:
                   row[i] = float(row[i])
                except ValueError:
                   pass 


    def drop_rows(self, row_indexes_to_drop):
        """Remove rows from the table data.

        Parameters:
            row_indexes_to_drop (list of int): list of row indexes to remove from the table data.
        """


        for i in sorted(set(row_indexes_to_drop), reverse=True):
            del self.data[i]


    def load_from_file(self, filename):
        """Load column names and data from a CSV file.

        Parameters:
            filename (str): relative path for the CSV file to open and load the contents of.

        Returns:
            MyPyTable: returns self so the caller can write code like
                table = MyPyTable().load_from_file(fname)

        Notes:
            Uses the csv module.
            First row of CSV file is assumed to be the header.
            Calls convert_to_numeric() after load.
        """
        with open(filename, "r", newline = "") as file:
            reader = csv.reader(file)
            self.column_names = next(reader)
            self.data = list(reader)
        self.convert_to_numeric()
        
        return self

    def save_to_file(self, filename):
        """Save column names and data to a CSV file.

        Parameters:
            filename (str): relative path for the CSV file to save the contents to.

        Notes:
            Uses the csv module.
        """
        with open(filename, "w", newline = "") as file:
            writer = csv.writer(file)
            writer.writerow(self.column_names)
            writer.writerows(self.data)


    def find_duplicates(self, key_column_names):
        """Returns a list of indexes representing duplicate rows.
        Rows are identified uniquely based on key_column_names.

        Parameters:
            key_column_names (list of str): column names to use as row keys.

        Returns:
            list of int: list of indexes of duplicate rows found

        Notes:
            Subsequent occurrence(s) of a row are considered the duplicate(s).
            The first instance of a row is not considered a duplicate.
        """

        key_dict = {}
        index_list = []

        for i in range(len(self.data)):
            row = self.data[i]

            key_values = []
            for name in key_column_names:
                col_index = self.column_names.index(name)
                key_values.append(row[col_index])

            if key_values in key_dict.values():
                index_list.append(i)

            key_dict[i] = key_values

        return index_list

    
    def remove_rows_with_missing_values(self):
        """Remove rows from the table data that contain a missing value ("NA")."""

        keep_rows = []

        for row in self.data:
            if "NA" not in row:
                keep_rows.append(row)

        self.data = keep_rows
        

    def replace_missing_values_with_column_average(self, col_name):
        """For columns with continuous data, fill missing values in a column
        by the column's original average.

        Parameters:
            col_name (str): name of column to fill with the original average (of the column).
        """

        col_index = self.column_names.index(col_name)

        count = 0
        length = 0
        for row in self.data:
            if row[col_index] != "NA":
                count += row[col_index]
                length += 1
        if length == 0:
            return

        avg_val = count / length

        # Second: replace missing values with the average
        for row in self.data:
            if row[col_index] == "NA":
                row[col_index] = avg_val

            

   

    def compute_summary_statistics(self, col_names):
        """Calculates summary stats for this MyPyTable and stores the stats in a new MyPyTable.
            min: minimum of the column
            max: maximum of the column
            mid: mid-value (AKA mid-range) of the column
            avg: mean of the column
            median: median of the column

        Parameters:
            col_names (list of str): names of the numeric columns to compute summary stats for.

        Returns:
            MyPyTable: stores the summary stats computed. The column names and their order
                is as follows: ["attribute", "min", "max", "mid", "avg", "median"]

        Notes:
            Missing values in the columns to compute summary stats
            should be ignored.
            Assumes col_names only contains the names of columns with numeric data.
        """
        
        summary_rows = []

        for name in col_names:
            values = self.get_column(name, include_missing_values=False)

            # Skip columns with no values to calculate statistics from
            if len(values) == 0:
                continue

            min_val = min(values)
            max_val = max(values)
            mid_val = (min_val + max_val) / 2
            avg_val = sum(values) / len(values)

            # Sort the values to find the median
            values.sort()
            middle = len(values) // 2

            if len(values) % 2 == 1:
                median_val = values[middle]
            else:
                median_val = (values[middle - 1] + values[middle]) / 2

            summary_rows.append([
                name, min_val, max_val, mid_val, avg_val, median_val
            ])

        return MyPyTable(
            ["attribute", "min", "max", "mid", "avg", "median"],
            summary_rows
        )

    def perform_inner_join(self, other_table, key_column_names):
        """Return a new MyPyTable that is this MyPyTable inner joined
        with other_table based on key_column_names.

        Parameters:
            other_table (MyPyTable): the second table to join this table with.
            key_column_names (list of str): column names to use as row keys.

        Returns:
            MyPyTable: the inner joined table.
        """
        self_key_indexes = []
        other_key_indexes = []

        for name in key_column_names:
            self_key_indexes.append(self.column_names.index(name))
            other_key_indexes.append(other_table.column_names.index(name))

        joined_column_names = self.column_names.copy()
        other_extra_indexes = []

        for i in range(len(other_table.column_names)):
            name = other_table.column_names[i]

            if name not in key_column_names:
                joined_column_names.append(name)
                other_extra_indexes.append(i)

        joined_rows = []

        for row in self.data:
            for other_row in other_table.data:
                matches = True

                for i in range(len(key_column_names)):
                    self_index = self_key_indexes[i]
                    other_index = other_key_indexes[i]

                    if row[self_index] != other_row[other_index]:
                        matches = False
                        break

                if matches:
                    joined_row = row.copy()

                    for i in other_extra_indexes:
                        joined_row.append(other_row[i])

                    joined_rows.append(joined_row)

        return MyPyTable(joined_column_names, joined_rows)

    def perform_full_outer_join(self, other_table, key_column_names):
        """Return a new MyPyTable that is this MyPyTable fully outer joined with
        other_table based on key_column_names.

        Parameters:
            other_table (MyPyTable): the second table to join this table with.
            key_column_names (list of str): column names to use as row keys.

        Returns:
            MyPyTable: the fully outer joined table.

        Notes:
            Pads attributes with missing values with "NA".
        """

        self_key_indexes = []
        other_key_indexes = []

        for name in key_column_names:
            self_key_indexes.append(self.column_names.index(name))
            other_key_indexes.append(other_table.column_names.index(name))

        joined_column_names = self.column_names.copy()
        other_extra_indexes = []

        for i in range(len(other_table.column_names)):
            name = other_table.column_names[i]

            if name not in key_column_names:
                joined_column_names.append(name)
                other_extra_indexes.append(i)

        joined_rows = []
        matched_other_indexes = []

        for row in self.data:
            found_match = False

            for j in range(len(other_table.data)):
                other_row = other_table.data[j]
                matches = True

                for i in range(len(key_column_names)):
                    self_index = self_key_indexes[i]
                    other_index = other_key_indexes[i]

                    if row[self_index] != other_row[other_index]:
                        matches = False
                        break

                if matches:
                    found_match = True
                    matched_other_indexes.append(j)

                    joined_row = row.copy()

                    for i in other_extra_indexes:
                        joined_row.append(other_row[i])

                    joined_rows.append(joined_row)

            if not found_match:
                joined_row = row.copy()

                for i in other_extra_indexes:
                    joined_row.append("NA")

                joined_rows.append(joined_row)

        for j in range(len(other_table.data)):
            if j not in matched_other_indexes:
                other_row = other_table.data[j]

                joined_row = ["NA"] * len(self.column_names)

                for i in range(len(key_column_names)):
                    self_index = self_key_indexes[i]
                    other_index = other_key_indexes[i]
                    joined_row[self_index] = other_row[other_index]

                for i in other_extra_indexes:
                    joined_row.append(other_row[i])

                joined_rows.append(joined_row)

        return MyPyTable(joined_column_names, joined_rows)


